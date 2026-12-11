#!/bin/bash
# Runs ON the rental box, from box7b.sh up. Idempotent: safe to run again.
set -u
cd /workspace/cgp-audit || { echo "no /workspace/cgp-audit"; exit 1; }
mkdir -p logs/7b runs data
PY=/venv/main/bin/python; [ -x $PY ] || PY=$(command -v python3)
echo "python: $PY ($($PY --version 2>&1))"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || { echo "no GPU visible"; exit 1; }

# Dependencies: install only what is missing, never touch torch.
MISSING=$($PY - <<'PYEOF'
import importlib.util
need = {"transformers": "transformers==5.15.1", "peft": "peft==0.18.0", "datasets": "datasets==4.5.0",
        "sklearn": "scikit-learn>=1.3", "scipy": "scipy>=1.11", "pandas": "pandas>=2.0",
        "yaml": "pyyaml>=6.0", "tqdm": "tqdm>=4.66", "huggingface_hub": "huggingface_hub"}
miss = [spec for mod, spec in need.items() if importlib.util.find_spec(mod) is None]
try:
    import transformers
    # the published 7B arm ran on the 5.15 line (artifact README); keep the rerun on it
    if transformers.__version__ != "5.15.1":
        miss.append("transformers==5.15.1")
except Exception:
    pass
print(" ".join(miss))
PYEOF
)
if [ -n "$MISSING" ]; then
  echo "installing: $MISSING"
  read -ra SPECS <<< "$MISSING"
  $PY -m pip install -q --no-cache-dir "${SPECS[@]}" 2>&1 | tail -2
fi
$PY -c "import torch, transformers, peft; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| transformers', transformers.__version__, '| peft', peft.__version__)" || exit 1
PYTHONPATH=. $PY -c "import scripts.run_audit, scripts.causal_tests, scripts.null_lofo, scripts.null_by_layer, scripts.matched_causal, scripts.direction_overlap, scripts.refit_null, scripts.eval_geometry_sweep, scripts.cache_base_completions, scripts.run7b_queue; print('all job scripts import')" || exit 1

# HF cache: on disk when the container has room for the 15 GB model plus adapters, else RAM.
FREE=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)
if [ "${FREE:-0}" -ge 45 ]; then HF=/workspace/.hf_home; else HF=/dev/shm/hf; fi
mkdir -p $HF
echo "export HF_HOME=$HF" > run7b/env.sh
echo "disk free ${FREE}G -> HF_HOME=$HF; RAM: $(free -g | awk '/Mem:/{print $2}')G"
echo "pids.max $(cat /sys/fs/cgroup/pids.max 2>/dev/null || echo n/a); memory.max $(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo n/a); ulimit -u $(ulimit -u)"

# The one 0.5B artefact the pipeline needs is the Hate base-completion cache (already
# shipped in data/); nothing else from the published runs is required.
[ -f data/base_completions.json ] || echo "WARNING: data/base_completions.json missing"

if pgrep -f run7b_queue.py > /dev/null; then
  echo "queue already running (pid $(pgrep -f run7b_queue.py | head -1)); not starting a second one"
  exit 0
fi
rm -f logs/DRAIN
N=$(nvidia-smi -L | grep -c '^GPU')
export HF_HOME=$HF PYTHONPATH=. TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
nohup $PY scripts/run7b_queue.py --workers "$N" ${QUEUE_ARGS:-} > logs/queue7b.out 2>&1 &
sleep 2
echo "queue launched with $N worker(s), pid $!; status in logs/status7b.txt"
