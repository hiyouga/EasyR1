# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import inspect
import re
from dataclasses import asdict
from typing import Iterable, Union

import torch
import torch.distributed as dist
from peft import PeftModel
from torch.distributed._tensor import DTensor
from torch.distributed.checkpoint.state_dict import get_model_state_dict
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp.fully_sharded_data_parallel import FullyShardedDataParallel as FSDP
from transformers import PreTrainedModel
from vllm import LLM
from vllm.distributed import parallel_state as vllm_ps

from ...protocol import DataProto, all_gather_data_proto
from ...utils.fsdp_utils import (
    load_fsdp_model,
    load_fsdp_submodule,
    offload_fsdp_model,
    offload_fsdp_submodule,
)
from ...utils.model_utils import print_gpu_memory_usage
from ...utils.vllm_utils import TensorLoRARequest
from .base import BaseShardingManager


class FSDPVLLMShardingManager(BaseShardingManager):
    def __init__(
        self,
        module: FSDP,
        inference_engine: LLM,
        device_mesh: DeviceMesh,
        use_param_offload: bool,
    ):
        self.module = module
        self.inference_engine = inference_engine
        self.device_mesh = device_mesh
        self.use_param_offload = use_param_offload
        self.loaded = False
        self.is_lora = isinstance(self.module._fsdp_wrapped_module, PeftModel)
        self._lora_sync_counter = 0

        self.world_size = dist.get_world_size()
        self.tp_size = vllm_ps.get_tensor_model_parallel_world_size()
        self.tp_rank = vllm_ps.get_tensor_model_parallel_rank()
        self.tp_group = vllm_ps.get_tensor_model_parallel_group().device_group

        # Record freed bytes to estimate memory usage correctly
        # https://github.com/vllm-project/vllm/pull/11743#issuecomment-2754338119
        self.freed_bytes = 0

        # Note that torch_random_states may be different on each dp rank
        self.torch_random_states = torch.cuda.get_rng_state()
        # get a random rng states
        gen_dp_rank = self.device_mesh["dp"].get_local_rank()
        torch.cuda.manual_seed(gen_dp_rank + 1000)  # make sure all tp ranks have the same random states
        self.gen_random_states = torch.cuda.get_rng_state()
        torch.cuda.set_rng_state(self.torch_random_states)

    def _rename_weight_keys(self, actor_weights: dict[str, Union[torch.Tensor, DTensor]], model: PreTrainedModel):
        # convert state dict keys: https://github.com/huggingface/transformers/pull/38385
        if not hasattr(model, "_checkpoint_conversion_mapping"):
            return actor_weights

        reverse_key_mapping = {v: k for k, v in model._checkpoint_conversion_mapping.items()}
        original_weights = {}
        for key, value in actor_weights.items():
            for pattern, replacement in reverse_key_mapping.items():
                replacement = replacement.lstrip("^")  # strip off un-needed chars and patterns
                replacement = re.sub(r"\(.*\)", "", replacement)
                key, n_replace = re.subn(pattern, replacement, key)
                # Early exit of the loop
                if n_replace > 0:
                    break

            original_weights[key] = value

        return original_weights

    def _make_weight_iterator(
        self, actor_weights: dict[str, Union[torch.Tensor, DTensor]]
    ) -> Iterable[tuple[str, torch.Tensor]]:
        for name, tensor in actor_weights.items():
            yield name, tensor.full_tensor() if isinstance(tensor, DTensor) else tensor

    @staticmethod
    def _normalize_lora_weight_key(module_name: str, lora_module_name: str) -> str:
        clean_prefix = re.sub(r"(?:^|\.)_fsdp_wrapped_module(?=\.|$)", "", module_name).lstrip(".")
        clean_suffix = re.sub(r"(?:^|\.)_fsdp_wrapped_module(?=\.|$)", "", lora_module_name).lstrip(".")
        # Strip PEFT adapter name segment (e.g. ".lora_A.default.weight" -> ".lora_A.weight")
        clean_suffix = re.sub(r"\.(lora_[AB]|lora_embedding_[AB])\.[^.]+\.(weight|bias)$", r".\1.\2", clean_suffix)
        if clean_prefix.startswith("base_model.model."):
            clean_prefix = clean_prefix[len("base_model.model.") :]
        if clean_suffix.startswith("base_model.model."):
            clean_suffix = clean_suffix[len("base_model.model.") :]
        if clean_prefix and clean_suffix.startswith(clean_prefix + "."):
            joined = clean_suffix
        else:
            joined = f"{clean_prefix}.{clean_suffix}" if clean_prefix else clean_suffix
        return f"base_model.model.{joined}"

    def _collect_lora_weights(self) -> dict:
        """Collect LoRA weights from each transformer layer.

        Note: extracts LoRA tensors directly from each layer's state_dict instead of calling
        get_peft_model_state_dict(peft_model, state_dict=layer_weights), because PEFT 0.22+
        returns an empty dict when given layer-relative state_dict keys.
        """
        lora_weights = {}
        for name, submodule in self.module.named_modules():
            # Transformer layers are typically named ...layers.N (numeric suffix).
            if not name.rsplit("layers.", 1)[-1].isdigit():
                continue

            if self.use_param_offload:
                load_fsdp_submodule(submodule)

            layer_weights = get_model_state_dict(submodule)
            for lora_module_name, lora_weight in layer_weights.items():
                if not re.search(r"\.(lora_[AB]|lora_embedding_[AB])\.", lora_module_name):
                    continue
                key = self._normalize_lora_weight_key(name, lora_module_name)
                if isinstance(lora_weight, DTensor):
                    lora_weights[key] = lora_weight.full_tensor().detach().cpu()
                else:
                    lora_weights[key] = lora_weight.detach().cpu()

            submodule._is_root = False
            if self.use_param_offload:
                offload_fsdp_submodule(submodule)

            torch.cuda.empty_cache()

        return lora_weights

    def _sync_weight_to_vllm(self):
        if self.use_param_offload and not self.is_lora:
            load_fsdp_model(self.module)

        if self.is_lora:
            peft_config = self.module._fsdp_wrapped_module.peft_config.get("default", None)
            actor_weights = self._collect_lora_weights()
        else:
            actor_weights = get_model_state_dict(self.module)
            actor_weights = self._rename_weight_keys(actor_weights, self.module._fsdp_wrapped_module)

        print_gpu_memory_usage("After gather model weights in sharding manager")

        model = self.inference_engine.llm_engine.model_executor.driver_worker.worker.model_runner.model
        if not self.is_lora:
            model.load_weights(self._make_weight_iterator(actor_weights))
        else:
            if not actor_weights:
                raise RuntimeError("Collected empty LoRA weights from FSDP actor.")

            llm_engine = self.inference_engine.llm_engine
            for old_lora_id in list(llm_engine.list_loras()):
                llm_engine.remove_lora(old_lora_id)

            self._lora_sync_counter += 1
            lora_int_id = self._lora_sync_counter
            lora_reqest = TensorLoRARequest(
                lora_name=f"{lora_int_id}",
                lora_int_id=lora_int_id,
                lora_path="/simon-stub-path",
                peft_config=asdict(peft_config),
                lora_tensors=actor_weights,
            )
            added = llm_engine.add_lora(lora_reqest)
            if added is False:
                raise RuntimeError(f"vLLM failed to add LoRA adapter id={lora_int_id}.")
            active_loras = list(llm_engine.list_loras())
            if lora_int_id not in active_loras:
                raise RuntimeError(f"vLLM LoRA id={lora_int_id} missing from active list {active_loras}.")

            if self.tp_rank == 0:
                lora_b_norm = sum(v.float().norm().item() for k, v in actor_weights.items() if "lora_B" in k)
                sample_key = next(iter(actor_weights))
                print(
                    f"[FSDPVLLMShardingManager] Synced LoRA id={lora_int_id}, active={active_loras}, "
                    f"tensors={len(actor_weights)}, lora_B_sum_norm={lora_b_norm:.4f}, sample_key={sample_key}",
                    flush=True,
                )
            print_gpu_memory_usage("After load LoRA weights in sharding manager")

        del actor_weights
        if self.use_param_offload and not self.is_lora:
            offload_fsdp_model(self.module)

        torch.cuda.empty_cache()
        print_gpu_memory_usage("After sync model weights in sharding manager")

    def load_vllm_and_sync_weights(self):
        """Load vllm engine and sync model weights to vllm model."""
        # NOTE: Basically, we only need `torch.cuda.empty_cache()` before vllm wake_up and
        # after vllm sleep, since vllm has its own caching memory allocator CuMemAllocator.
        # Out of vllm scope, we should avoid empty cache to let pytorch using caching memory
        # to speed up memory allocations.
        #
        # pytorch: https://pytorch.org/docs/stable/notes/cuda.html#memory-management
        # vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/device_allocator/cumem.py#L103
        torch.cuda.empty_cache()
        assert self.loaded is False, "vllm engine has already been loaded"
        self.loaded = True

        print_gpu_memory_usage("Before vllm wake up in sharding manager")
        if "tags" in inspect.signature(self.inference_engine.wake_up).parameters:
            self.inference_engine.wake_up(tags=["weights"])
        else:
            self.inference_engine.wake_up()

        self._sync_weight_to_vllm()

        if "tags" in inspect.signature(self.inference_engine.wake_up).parameters:
            self.inference_engine.wake_up(tags=["kv_cache"])

        print_gpu_memory_usage("After vllm wake up in sharding manager")
        # important: need to manually set the random states of each tp to be identical.
        if self.device_mesh is not None:
            self.torch_random_states = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(self.gen_random_states)

    def offload_vllm(self):
        """Offload vllm engine."""
        assert self.loaded is True, "vllm engine has not been loaded"
        self.loaded = False

        print_gpu_memory_usage("Before vllm offload in sharding manager")
        free_bytes_before_sleep = torch.cuda.mem_get_info()[0]
        self.inference_engine.sleep(level=1)
        free_bytes_after_sleep = torch.cuda.mem_get_info()[0]
        self.freed_bytes = free_bytes_after_sleep - free_bytes_before_sleep
        print_gpu_memory_usage("After vllm offload in sharding manager")

        self.module.train()
        # Drain vLLM's multimodal encoder cache before empty_cache so the freed image-embedding
        # tensors are actually released (see _drain_vllm_encoder_cache for details).
        self._drain_vllm_encoder_cache()
        torch.cuda.empty_cache()  # add empty cache after each compute

        # restore random states
        if self.device_mesh is not None:
            self.gen_random_states = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(self.torch_random_states)

    def _drain_vllm_encoder_cache(self):
        """Release vLLM's per-mm-hash GPU encoder cache between rollout steps.

        For multimodal models, vLLM's V1 ``GpuModelRunner`` keeps an ``encoder_cache``
        (``dict[mm_hash -> GPU tensor]`` of image/video encoder outputs). Entries are only evicted
        by the scheduler's ``EncoderCacheManager`` under capacity pressure (it frees the oldest
        entries only when a new request needs slots). In the colocated HybridEngine setup each
        training step runs a single bounded ``generate`` call and then sleeps, so that pressure
        never builds: finished-request entries are never reclaimed and the cache grows by roughly
        one entry per image per step, leaking GPU memory across steps until an OOM in the actor
        update. ``sleep(level=1)`` only offloads model weights, not this cache, and
        ``torch.cuda.empty_cache()`` cannot reclaim it because the entries are still referenced.

        Generation has fully completed by the time we offload (no unfinished requests), so it is
        safe to drop the runner's cached tensors and reset the scheduler's cache-manager accounting
        to its empty state. Best-effort and guarded: any vLLM-internal layout change degrades to a
        no-op rather than breaking training.
        """
        try:
            runner = self.inference_engine.llm_engine.model_executor.driver_worker.worker.model_runner
            encoder_cache = getattr(runner, "encoder_cache", None)
            if isinstance(encoder_cache, dict):
                encoder_cache.clear()
        except Exception:
            pass

        # Reset the scheduler-side EncoderCacheManager so the freed slots are reclaimed. The
        # scheduler lives on the in-process EngineCore for the external_launcher (SPMD) backend.
        try:
            engine_core = self.inference_engine.llm_engine.engine_core
            engine_core = getattr(engine_core, "engine_core", engine_core)  # unwrap in-process client
            scheduler = getattr(engine_core, "scheduler", None)
            manager = getattr(scheduler, "encoder_cache_manager", None)
            if manager is not None and not scheduler.has_unfinished_requests():
                manager.num_free_slots = manager.cache_size
                manager.num_freeable_slots = manager.cache_size
                manager.cached.clear()
                if hasattr(manager, "freeable"):
                    manager.freeable.clear()
                manager.freed.clear()
        except Exception:
            pass

    def preprocess_data(self, data: DataProto) -> DataProto:
        """All gather across tp group to make each rank has identical input."""
        all_gather_data_proto(data, size=self.tp_size, group=self.tp_group)
        return data

    def postprocess_data(self, data: DataProto) -> DataProto:
        """Get chunk data of this tp rank since we do all gather in preprocess."""
        if self.tp_size > 1:
            data = data.chunk(chunks=self.tp_size)[self.tp_rank]

        return data
