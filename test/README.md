# Unit Test (UT) Guide

This project uses `pytest` for unit testing. All test cases are under the `test/` directory.

## 1. Environment Setup
- Recommended Python 3.11 or above.
- Install dependencies:
  ```sh
  pip install -r ../requirements.txt
  pip install pytest
  ```

## 2. Test Directory Structure

Tests are split into two **tiers**, then by hardware backend
(`test_cpu/`, `test_cuda/`, `test_hpu/`, `test_xpu/`, `test_ark/`, `test_mlx/`):

- **`unit/`** — fast, self-contained tests. Run on **every PR** (`unit-test*.yml`).
- **`integration/`** — tests against third-party frameworks (vLLM, SGLang,
  LLMCompressor, INC, HuggingFace). Run **nightly** — CPU via
  `nightly-test-cpu.yml`, XPU via `nightly-test-xpu.yml`, CUDA via `nightly-test-cuda.yml`.
- End-to-end tests (full models / real inference engines) are not under `test/`; they live in
  `.azure-pipelines/scripts/e2e/` and run **weekly** via `weekly-test-e2e.yml` (see its `README.md`).

Hardware-agnostic unit tests live in `unit/common/` and are run by the CPU, CUDA and XPU unit pipelines.

Within `unit/test_cpu/` and `unit/test_cuda/`, tests are grouped by functionality:

- **core/** - Core AutoRound API and quantization workflows
- **quantization/** - Quantization techniques (mixed-bit, MXFP, NVFP4, activation quant)
- **export/** - Model serialization (GGUF, AutoGPTQ, AutoRound format)
- **backends/** - Inference backends (Torch, Marlin, Triton, ExLlamaV2)
- **models/** - Architecture-specific tests (MLLMs, VLMs, MoE, Diffusion, Omni)
- **schemes/** - Quantization scheme selection and configuration
- **utils/** - Calibration datasets, logging, CLI, model loading
- **advanced/** - Multi-GPU, FP8 input, custom pipelines

## 3. Shared Test Utilities

### conftest.py
Pytest configuration file that:
- Adds parent directory to `sys.path` for easy debugging without installation
- Defines HPU-specific test options (`--mode=compile/lazy`)
- Imports all fixtures from `fixtures.py`

### fixtures.py
Provides reusable pytest fixtures for testing:

**Model Fixtures:**
- `tiny_opt_model_path` - OPT-125M model with 2 layers (session scope)
- `tiny_qwen_model_path` - Qwen-0.6B model with 2 layers
- `tiny_lamini_model_path` - LaMini-GPT-124M with 2 layers
- `tiny_gptj_model_path` - Tiny GPT-J model
- `tiny_phi2_model_path` - Phi-2 model with 2 layers
- `tiny_deepseek_v2_model_path` - DeepSeek-V2-Lite with 2 layers
- `tiny_qwen_moe_model_path` - Qwen-1.5-MoE with 2 layers
- `tiny_qwen_vl_model_path` - Qwen2-VL-2B with 2 layers (vision model)
- `tiny_qwen_2_5_vl_model_path` - Qwen2.5-VL-3B with 2 layers

**Data Fixtures:**
- `dataloader` - Simple calibration dataloader with 4 text samples

All model fixtures:
- Use session scope to avoid reloading models for each test
- Automatically save tiny models to `./tmp/` directory
- Clean up temporary files after test session ends

### helpers.py
Utility functions for testing:

**Model Path Resolution:**
```python
get_model_path(model_name)  # Automatically finds local or remote model path
```

**Predefined Model Paths:**
```python
opt_name_or_path  # facebook/opt-125m
qwen_name_or_path  # Qwen/Qwen3-0.6B
lamini_name_or_path  # MBZUAI/LaMini-GPT-124M
qwen_vl_name_or_path  # Qwen/Qwen2-VL-2B-Instruct
# ... and more
```

**Model Manipulation:**
```python
get_tiny_model(model_path, num_layers=2)  # Create tiny model by slicing layers
save_tiny_model(model_path, save_path)  # Save tiny model to disk
```

**Model Inference:**
```python
model_infer(model, tokenizer, input_text)  # Run inference and return output
```

**Data Utilities:**
```python
DataLoader()  # Simple dataloader for calibration datasets
```

## 4. Writing New Tests

### Basic Example
```python
# unit/test_cpu/quantization/test_new_method.py
import pytest
from auto_round import AutoRound
from test.helpers import opt_name_or_path


class TestNewQuantMethod:
    def test_quantization(self, tiny_opt_model_path, dataloader):
        """Test new quantization method."""
        autoround = AutoRound(model=tiny_opt_model_path, bits=4, group_size=128, iters=2, dataset=dataloader)
        autoround.quantize()
        assert autoround is not None
```

### Using Helpers and Fixtures
```python
from test.helpers import model_infer, opt_name_or_path, get_model_path


def test_model_inference(tiny_opt_model_path):
    # Use predefined model path
    model_name = opt_name_or_path

    # Or resolve custom model path
    custom_model = get_model_path("custom/model-name")

    # Run inference using helper
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(tiny_opt_model_path)
    tokenizer = AutoTokenizer.from_pretrained(tiny_opt_model_path)
    output = model_infer(model, tokenizer, "Hello world")
```

### Placement Guidelines
- **Fast & self-contained** → `unit/test_<hw>/<category>/`
- **Needs a third-party framework** (vLLM, SGLang, LLMC, INC) → `integration/test_<hw>/`
- **Full model / real inference engine** → a case row in `.azure-pipelines/scripts/e2e/cases/`
- **CPU-specific** → `*/test_cpu/`, **CUDA-specific** → `*/test_cuda/`
- **Device-agnostic** → `unit/common/`, which is re-run on every backend (CPU, CUDA, XPU). Only place a test
  here if it runs on the active accelerator (e.g. default `device_map` or `get_major_device()`); tests that only
  touch CPU tensors belong in `unit/test_cpu/` to avoid duplicate runs.
- Import from parent: `from test.helpers import ...`

### CI Markers and Timeouts

- For long-running or non-critical tests under `test_cuda/`, use
  `@pytest.mark.skip_ci(reason="...")` and provide a clear reason why the test should not run in CI.
- In CI, each test function has a default timeout of **30 seconds**, while each test file has a timeout of
  **10 minutes**.
- Prefer simplifying a test so that it completes within the default timeout. If the test cannot be reduced further,
  extend its timeout with `@pytest.mark.timeout(seconds)`. If a test file exceeds the 10-minute limit, split its tests
  into smaller files whenever possible.

```python
@pytest.mark.timeout(120)
def test_long_running_case(): ...


@pytest.mark.skip_ci(reason="Time-consuming accuracy evaluation; covered by nightly tests")
def test_optional_accuracy_evaluation(): ...
```

### Fuzz (Property-Based) Tests

Fuzz tests use [Hypothesis](https://hypothesis.readthedocs.io/) and live in folders named `<area>_fuzz/`:

- **Tensor / numeric fuzz** (quantizers, packing, GGUF) → `unit/common/<area>_fuzz/`. They run on the
  accelerator of the CI machine executing them (CUDA or XPU, else CPU). Override with `AR_FUZZ_DEVICE=cpu`.
- **Pure-Python / CPU-only fuzz** (parsers, path safety) → `unit/test_cpu/<area>_fuzz/`.
- Shared strategies and oracles (tensor recipes, value patterns, grid/monotonicity checks) are in
  `test/fuzz_helpers.py`; import them with `from test.fuzz_helpers import ...`.
- Assert **properties** against an independent oracle (round-trips, reference implementations,
  invariants), not hard-coded outputs. Use `hypothesis.note(...)` to log context for failures.

Two Hypothesis profiles are registered in `conftest.py`:

| Profile | Selection | Behaviour |
|---------|-----------|-----------|
| `ci` (default) | `AR_FUZZ_PROFILE=ci` | 25 examples, derandomized, no example database: fast and reproducible in PR CI |
| `deep` | `AR_FUZZ_PROFILE=deep` | 500 random examples per test, for local or nightly bug hunting; failing examples are saved in `.hypothesis/` (git-ignored) and replayed first on the next run |

`AR_FUZZ_MAX_EXAMPLES=<n>` overrides the example budget of either profile. Expensive properties can
scale it per test with `@scaled_settings(factor)`; security-relevant shapes that must never be missed
should also be pinned with `@example(...)`.

```sh
pytest unit/common/quant_fuzz/                              # ci profile
AR_FUZZ_PROFILE=deep pytest unit/test_cpu/parsing_fuzz/     # deep exploration
pytest unit/common/packing_fuzz/ --runxfail                 # confirm known bugs still reproduce
```

Real bugs found by fuzzing are recorded as `@pytest.mark.xfail(strict=True, reason="fuzz-found: ...")`
with a minimal, targeted strategy, so CI stays green while the bug is open and turns red (XPASS) once it is
fixed. When fixing such a bug, remove the `xfail` marker in the same PR. A failing example can be replayed
with the `@reproduce_failure(...)` decorator that Hypothesis prints.

## 5. Running Tests

```sh
# Run all fast unit tests (the default `testpaths` in pytest.ini)
pytest

# Run a specific tier / hardware
pytest unit/test_cpu/
pytest integration/test_cpu/

# Run specific category
pytest unit/test_cpu/quantization/

# Run specific file
pytest unit/test_cpu/core/test_autoround.py

# Run specific test
pytest -k "test_layer_config"

# Run with verbose output
pytest -v -s
```

## 6. Hardware-Specific Requirements
- **unit/test_cpu/**: Install `pip install -r unit/test_cpu/requirements.txt`
- **unit/test_cuda/**: Install `pip install -r unit/test_cuda/requirements.txt`
  - VLM: `pip install -r unit/test_cuda/requirements_vlm.txt`
  - Diffusion: `pip install -r unit/test_cuda/requirements_diffusion.txt`
  - LLMC: `pip install -r unit/test_cuda/requirements_llmc.txt`
  - SGLang: `pip install -r unit/test_cuda/requirements_sglang.txt`

## 7. Contributing
When adding new tests:
1. Place in appropriate category subdirectory
2. Use existing fixtures and helpers
3. Clean up resources in teardown methods
4. Use descriptive names and docstrings

For questions, open an issue.
