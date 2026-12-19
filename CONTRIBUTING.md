# Contributing to EasyR1

Thank you for contributing to EasyR1! Please review and respect our [Code of Conduct](.github/CODE_OF_CONDUCT.md) when participating in the community.

## Development Setup

1. **Requirements**
   - Python 3.9+
   - CUDA-enabled NVIDIA GPU for full RL training (we recommend using the [`Dockerfile`](Dockerfile) or pre-built `hiyouga/verl` container images documented in [`README.md`](README.md); linting and unit tests can run on CPU)
   - Core runtime dependencies (see [`README.md`](README.md) and [`requirements.txt`](requirements.txt)): `transformers>=4.54.0,<5.0.0`, `flash-attn>=2.4.3`, `vllm>=0.8.3`
   - Git (and optionally [`uv`](https://docs.astral.sh/uv/), which `Makefile` and CI use automatically when installed)

2. **Fork and clone the repository**
   ```bash
   git clone https://github.com/<your-username>/EasyR1.git
   cd EasyR1
   git remote add upstream https://github.com/hiyouga/EasyR1.git
   ```

3. **Create a virtual environment**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   # or with uv:
   uv venv && source .venv/bin/activate
   ```

4. **Install dependencies**

   Full editable installation on a GPU machine:
   ```bash
   pip install -e .

   # Optional: install `pre-commit` and `ruff` (`dev` extra in `setup.py`) plus `pytest`
   pip install -e ".[dev]" pytest
   ```

   Lightweight CPU-only setup for linting and unit tests (matching [`.github/workflows/tests.yml`](.github/workflows/tests.yml), without GPU-only packages such as `flash-attn` and `vllm`):
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   pip install -r .github/requirements-test.txt
   pip install --no-deps -e .
   ```

5. **Verify installation**

   EasyR1 is built on [veRL](https://github.com/volcengine/verl) and installs under the `verl` Python package name (configured in [`pyproject.toml`](pyproject.toml) and [`setup.py`](setup.py)):
   ```bash
   python3 -c "import verl; print(verl.__version__)"
   ```

## Project Structure

```text
EasyR1/
├── verl/                    # Main Python package (`import verl`)
│   ├── models/              # Model monkey patches and transformer integrations
│   ├── single_controller/   # Ray distributed controller abstractions
│   ├── trainer/             # RL training loop, core algorithms, data loader, and metrics
│   ├── utils/               # Checkpoint, dataset, FSDP, Ulysses, vLLM, tokenizer, and logger utilities
│   ├── workers/             # Actor, critic, rollout, reward, and sharding manager workers
│   └── protocol.py          # Data transfer protocol (`DataProto`)
├── examples/                # Training scripts, config.yaml, prompt templates, and reward functions
├── scripts/                 # Utility scripts (e.g., `model_merger.py` for checkpoint merging)
├── tests/                   # Unit tests and license header verification (`check_license.py`)
├── assets/                  # Figures and performance baselines (`baselines.md`)
├── Dockerfile               # Container build definition for GPU training environments
├── Makefile                 # Shortcuts for style, quality, license, pre-commit, test, and build
├── pyproject.toml           # Build system and Ruff linter/formatter configuration
└── setup.py                 # Package metadata and dependencies (`verl`)
```

## Making Changes

1. **Create a feature branch**
   ```bash
   git checkout -b feat/your-feature-name
   ```

2. **Code style and quality checks**
   - Follow PEP 8 and the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html), enforced via [Ruff](https://docs.astral.sh/ruff/) in [`pyproject.toml`](pyproject.toml) (`target-version = "py39"`, `line-length = 119`, 4-space indentation, double quotes).
   - Use type hints for function signatures and docstrings for public functions and classes.
   - Include the Apache 2.0 copyright header (`# Copyright 2024 Bytedance Ltd. and/or its affiliates`) at the top of new Python files under `verl/`, `scripts/`, `tests/`, and `setup.py` (checked by `tests/check_license.py` in CI).
   - Run Ruff linting, formatting, and license checks locally before committing (`Makefile` targets automatically use `uv` / `uvx` if available):
     ```bash
     # Auto-fix lint issues and format code (or `make style`)
     ruff check examples scripts tests verl setup.py --fix
     ruff format examples scripts tests verl setup.py

     # Verify lint rules and formatting without modifying files (or `make quality`)
     ruff check examples scripts tests verl setup.py
     ruff format --check examples scripts tests verl setup.py

     # Check Apache 2.0 license headers (or `make license`)
     python3 tests/check_license.py scripts tests verl setup.py

     # Optional: install and run pre-commit hooks (or `make commit`)
     pre-commit install
     pre-commit run --all-files
     ```

3. **Run unit tests**
   ```bash
   pytest -vv tests/
   # or: make test
   ```

4. **Commit, sync with upstream, and push**
   ```bash
   git add .
   git commit -m "[trainer] add your feature"
   git fetch upstream
   git rebase upstream/main
   git push -u origin feat/your-feature-name
   ```

## Pull Request Process

1. Fork [`hiyouga/EasyR1`](https://github.com/hiyouga/EasyR1) and create a branch from `main` (direct commits to `main` are blocked by `pre-commit`).
2. Keep changes focused and add or update unit tests in `tests/` when modifying code behavior.
3. Ensure `make quality`, `make license`, and `make test` pass locally.
4. Submit a Pull Request against `hiyouga/EasyR1` with a clear summary of motivation, changes, and verification results.

## Reporting Issues

- Open an issue using the [Bug Report template](.github/ISSUE_TEMPLATE/bug_report.md) on GitHub Issues.
- Include your OS, GPU model, CUDA version, Python version, and `transformers` / `vllm` versions.
- Provide minimal, reproducible steps and relevant error logs or tracebacks.

## License

By contributing to EasyR1, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).
