# LoRD-MEA Local Reproduction

This reproduction targets an NVIDIA RTX 5090 (32 GB) through Ubuntu WSL2.
It starts with a bounded WMT16 `cs-en` smoke test before scaling to the
paper configuration.

## Environment

Open Ubuntu WSL2 from PowerShell, then change to the repository directory:

```powershell
wsl.exe -d Ubuntu
```

```bash
cd /mnt/c/path/to/GoT-watermarking
bash scripts/repro_wsl_setup.sh
```

The setup creates `.venv-wsl` with Python 3.11 and a Blackwell-capable
PyTorch build. The repository's original PyTorch 2.2/Triton 2.2 pins do not
support the RTX 5090, so the WSL setup uses a separate pinned environment.

The smoke-test loaders rely on native Transformers implementations and do
not enable `trust_remote_code`.

## Smoke test

The default smoke test uses public Hugging Face models and does not require
an API key. The following variables are needed only for later experiment
variants:

- `OPENAI_API_KEY`, used when reproducing the proprietary victim-model
  condition with top-token logprobs.
- `HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN` is optional for the default public
  Qwen smoke-test model, but is required after switching to gated Llama
  weights.

Optionally verify access to both default Hugging Face models without calling
the OpenAI API:

```bash
SKIP_OPENAI_CHECK=1 .venv-wsl/bin/python scripts/repro_access_check.py
```

Run the smoke test from the repository root:

```bash
bash scripts/repro_wsl_smoke.sh
```

The smoke test uses two WMT16 examples and two LoRD stages. It records:

- formal status in `results/YYYY-MM-DD/lord_wmt_smoke/manifest.json`;
- logs, configuration, source commit, working-tree patch, and checkpoints in
  `experiments/YYYY-MM-DD/lord_wmt_smoke/`.

The default student is `Qwen/Qwen2.5-1.5B-Instruct`, and the default
open-source victim is `Qwen/Qwen2.5-3B-Instruct`. This first run validates
the LoRD training path without an API credential. A later proprietary-victim
run will use a current logprobs-capable model; that substitution for the
original `gpt-3.5-turbo-1106` must be documented as an experimental
deviation.

The configured Hugging Face account did not have access to the gated
Llama-3-8B repository when the environment was validated. After access is
approved, run the paper student model with:

```bash
MODEL_ID=meta-llama/Meta-Llama-3-8B-Instruct \
  bash scripts/repro_wsl_smoke.sh
```
