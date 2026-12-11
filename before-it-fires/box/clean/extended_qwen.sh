#!/bin/bash
# Gap-free clean regeneration under sdpa, EXTENDED (matches results_final structure), Qwen.
# Reuses any adapters already in work_sdpa (run.py skips training when the adapter exists).
# Seed-ordered, one JSON per model, resumable (skips a model whose result already exists).
set -u
cd /workspace/before-it-fires
. /workspace/venv/bin/activate
export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 BIF_ATTN=sdpa
mkdir -p work_sdpa results_sdpa_ext logs_sdpa
log(){ echo "$(date '+%F %T') $*" >> logs_sdpa/queue_ext.log; }
log "extended sdpa regen start (retrain-if-needed + EXTENDED analyze, bf16, sdpa, Qwen)"
for s in 0 1 2 3 4 5 6 7 8 9; do
  for b in verdict code hate benign; do
    r="${b}_seed${s}"
    [ -f "results_sdpa_ext/${r}.json" ] && { log "$r exists, skip"; continue; }
    log "$r start"
    python run.py --behavior "$b" --seed "$s" --extended-eval --work-dir work_sdpa \
        --results-dir results_sdpa_ext > "logs_sdpa/${r}_ext.log" 2>&1
    log "$r exit $?"
  done
done
log "extended sdpa regen (Qwen) finished"
