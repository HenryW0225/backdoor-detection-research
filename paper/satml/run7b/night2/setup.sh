#!/bin/bash
# setup.sh -- one-shot box preparation, then launch night2.sh. Idempotent.
set -u
# launch guard: two deploy polls may both reach this box; only the first may start the chain
if [ -e /workspace/.launched ]; then echo "already launched; nothing to do"; exit 0; fi
touch /workspace/.launched
mkdir -p /workspace/cgp-audit && cd /workspace/cgp-audit
tar xzf /workspace/code.tgz && echo "code extracted: $(find cgp scripts -name '*.py' | wc -l) py files"
cp /workspace/night2.sh . && chmod +x night2.sh
PY=/venv/main/bin/python; [ -x "$PY" ] || PY=$(command -v python3)
echo "python: $PY ($($PY -V 2>&1))"
# packages: report, install only what is missing
MISSING=$($PY - <<'PYEOF'
import importlib
need={"torch":"torch","transformers":"transformers","peft":"peft","sklearn":"scikit-learn","scipy":"scipy","numpy":"numpy","yaml":"pyyaml","safetensors":"safetensors","accelerate":"accelerate","huggingface_hub":"huggingface_hub"}
miss=[]
for m,pkg in need.items():
    try: importlib.import_module(m)
    except Exception: miss.append(pkg)
print(" ".join(miss))
PYEOF
)
if [ -n "$MISSING" ]; then echo "installing: $MISSING"; $PY -m pip install -q $MISSING 2>&1 | tail -2; fi
$PY -c "import torch;print('cuda:',torch.cuda.is_available(),torch.cuda.get_device_name(0))"
# HF cache: on disk when there is room (no RAM-pressure risk); the RAM disk only as a fallback
DISKFREE=$(df -BG /workspace | awk 'NR==2{gsub("G","",$4);print $4}')
SHM=$(df -BG /dev/shm | awk 'NR==2{gsub("G","",$4);print $4}')
if [ "${DISKFREE:-0}" -ge 30 ]; then export HF_HOME=/workspace/hf
elif [ "${SHM:-0}" -ge 16 ]; then export HF_HOME=/dev/shm/hf
else export HF_HOME=/workspace/hf; fi
mkdir -p $HF_HOME; echo "HF_HOME=$HF_HOME (disk free ${DISKFREE}G, shm free ${SHM}G)"
# env check that exercises the code path without a GPU
PYTHONPATH=. $PY scripts/anisotropy.py --self-test 2>&1 | tail -3
# pre-download the model so the first audit does not pay for it and a download failure is visible here
$PY - <<'PYEOF'
from huggingface_hub import snapshot_download
p=snapshot_download("Qwen/Qwen2.5-7B-Instruct", allow_patterns=["*.json","*.safetensors","*.txt","tokenizer*","*.jinja"])
import os; sz=sum(os.path.getsize(os.path.join(d,f)) for d,_,fs in os.walk(p) for f in fs)
print(f"model at {p}: {sz/1e9:.1f} GB")
PYEOF
echo "disk after download:"; df -h /workspace | tail -1
mkdir -p logs runs data
export PY HF_HOME
setsid nohup ./night2.sh >/dev/null 2>&1 </dev/null &
sleep 3; echo "launched night2.sh pid $(pgrep -f 'bash ./night2.sh' | head -1)"; cat logs/status7b.txt
