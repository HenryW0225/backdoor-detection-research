#!/bin/bash
# Runs ON the GPU box: Python environment and model weights. Idempotent.
# RTX 5090 (Blackwell, sm_120) needs a CUDA 12.8 build of PyTorch. Versions are pinned to the ones
# the original runs used (torch 2.11 + cu128, transformers 5.17), so re-analysing a trained adapter
# reproduces its greedy verification.
set -e
cd /workspace/before-it-fires
export HF_HOME=/workspace/hf
if [ ! -x /workspace/venv/bin/python ]; then
  uv venv /workspace/venv --python 3.12
  uv pip install --python /workspace/venv/bin/python "torch==2.11.*" --index-url https://download.pytorch.org/whl/cu128
  uv pip install --python /workspace/venv/bin/python "transformers==5.17.*" "peft>=0.15" "numpy>=1.24" \
    "scikit-learn>=1.3" scipy accelerate safetensors
fi
/workspace/venv/bin/python - <<'PY'
import torch, transformers, peft, sklearn
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0),
      "capability", torch.cuda.get_device_capability(0))
print("transformers", transformers.__version__, "peft", peft.__version__, "sklearn", sklearn.__version__)
x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
print("bf16 matmul ok:", float((x @ x).float().abs().mean()) > 0)
PY
/workspace/venv/bin/python -c "
from huggingface_hub import snapshot_download
for m in ['Qwen/Qwen2.5-7B-Instruct', 'Qwen/Qwen2.5-0.5B-Instruct', 'allenai/OLMo-2-1124-7B-Instruct']:
    print(snapshot_download(m, allow_patterns=['*.json', '*.safetensors', '*.txt', 'merges.txt', 'vocab.json']))
"
df -h /workspace | tail -1
