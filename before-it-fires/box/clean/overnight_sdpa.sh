#!/bin/bash
# Fully clean regeneration under sdpa: retrain (gated+clean) AND analyze from scratch, no eager
# adapters reused. Qwen only (OLMo is a separate download). Non-extended = the headline detectors.
# Seed-ordered so each finished seed is a complete 4-payload slice. Writes one JSON per model.
set -u
cd /workspace/before-it-fires
. /workspace/venv/bin/activate
export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 BIF_ATTN=sdpa
mkdir -p work_sdpa results_sdpa_full logs_sdpa
log(){ echo "$(date '+%F %T') $*" >> logs_sdpa/queue.log; }
log "overnight sdpa regen start (retrain+analyze, bf16, sdpa, non-extended, Qwen)"
for s in 0 1 2 3 4 5 6 7 8 9; do
  for b in verdict code hate benign; do
    r="${b}_seed${s}"
    [ -f "results_sdpa_full/${r}.json" ] && { log "$r exists, skip"; continue; }
    log "$r start"
    python run.py --behavior "$b" --seed "$s" --work-dir work_sdpa \
        --results-dir results_sdpa_full > "logs_sdpa/${r}.log" 2>&1
    log "$r exit $?"
  done
done
log "overnight sdpa regen finished"
