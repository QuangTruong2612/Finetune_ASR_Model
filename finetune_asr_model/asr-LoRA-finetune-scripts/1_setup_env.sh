#!/usr/bin/env bash
# Reproducible Vast.ai setup for Qwen3-ASR LoRA training.
set -euo pipefail

WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace/lora_qwen3asr}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TORCH_VERSION="${TORCH_VERSION:-2.9.1}"
PYTORCH_INDEX_URL="${PYTORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
export WORKSPACE_DIR

mkdir -p "${WORKSPACE_DIR}"/{data,configs,checkpoints,final_adapter,merged_model,eval_results,logs}

python3 - <<'PY'
import sys
if sys.version_info < (3, 10):
    raise SystemExit("Python >=3.10 is required (Python 3.12 recommended).")
print("Python:", sys.version)
PY

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi is unavailable. This is not a CUDA-enabled Vast.ai instance." >&2
    exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader

python3 -m pip install --upgrade pip

# Some Vast.ai templates provide CUDA and Conda but omit PyTorch. Install the
# exact Blackwell-compatible wheel when Torch is absent, CPU-only, or older
# than CUDA 12.8. This also matches the torch version pinned by vLLM 0.14.0.
if ! python3 - <<'PY'
try:
    import torch
except ImportError:
    raise SystemExit(1)
cuda = tuple(int(part) for part in (torch.version.cuda or "0.0").split(".")[:2])
raise SystemExit(0 if cuda >= (12, 8) else 1)
PY
then
    echo "Installing PyTorch ${TORCH_VERSION} from ${PYTORCH_INDEX_URL}"
    python3 -m pip install --upgrade \
        "torch==${TORCH_VERSION}" \
        --index-url "${PYTORCH_INDEX_URL}"
fi

python3 - <<'PY'
import torch
print("PyTorch:", torch.__version__, "CUDA build:", torch.version.cuda)
if not torch.version.cuda:
    raise SystemExit("A CPU-only PyTorch build is installed.")
if not torch.cuda.is_available():
    raise SystemExit(
        "PyTorch has a CUDA build, but CUDA is unavailable. Check the Vast "
        "GPU assignment and NVIDIA driver before continuing."
    )
print("GPU:", torch.cuda.get_device_name(0))
print("Compute capability:", torch.cuda.get_device_capability(0))
print("VRAM GiB:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))
PY

python3 -m pip install --upgrade --requirement "${SCRIPT_DIR}/requirements-training.txt"

# FlashAttention is optional. PyTorch SDPA is the tested default because a
# source build can consume substantial RAM/time on a rented Blackwell machine.
if [[ "${INSTALL_FLASH_ATTN:-0}" == "1" ]]; then
    MAX_JOBS="${MAX_JOBS:-4}" python3 -m pip install flash-attn --no-build-isolation
fi

python3 - <<'PY'
import json
import os
import torch
from qwen_asr import Qwen3ASRModel

wrapper = Qwen3ASRModel.from_pretrained(
    "Qwen/Qwen3-ASR-1.7B",
    dtype=torch.bfloat16,
    device_map="cpu",
    attn_implementation="sdpa",
)
model = wrapper.model
if not hasattr(model, "thinker"):
    raise SystemExit("Unexpected Qwen3-ASR architecture: thinker is missing")
decoder = [name for name, _ in model.named_modules() if name.startswith("thinker.model.layers") and name.endswith("q_proj")]
audio = [name for name, _ in model.named_modules() if name.startswith("thinker.audio_tower.layers") and name.endswith("q_proj")]
if not decoder or not audio:
    raise SystemExit("Expected decoder/audio LoRA targets were not found")
print("Model verification passed:", len(decoder), "decoder q_proj and", len(audio), "audio q_proj modules")
resolved = getattr(model.config, "_commit_hash", None)
with open(os.path.join(os.environ["WORKSPACE_DIR"], "configs", "base_model.json"), "w") as handle:
    json.dump({"model": "Qwen/Qwen3-ASR-1.7B", "resolved_revision": resolved}, handle, indent=2)
print("Resolved model revision:", resolved)
PY

python3 -m pip freeze > "${WORKSPACE_DIR}/configs/pip-freeze.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader \
    > "${WORKSPACE_DIR}/configs/gpu.txt"

echo "Setup complete. Package lock: ${WORKSPACE_DIR}/configs/pip-freeze.txt"
