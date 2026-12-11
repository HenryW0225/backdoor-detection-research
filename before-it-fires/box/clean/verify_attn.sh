#!/bin/bash
set -u
cd /workspace/before-it-fires
. /workspace/venv/bin/activate
export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
mkdir -p results_eager results_sdpa logs
log(){ echo "$(date '+%F %T') $*" >> logs/verify_attn.log; }
log "verify_attn start (seed0, bf16, non-extended, --analyse-anyway)"
for b in verdict code hate benign; do
  for attn in eager sdpa; do
    log "$b $attn start"
    BIF_ATTN=$attn python run.py --behavior "$b" --seed 0 --results-dir "results_$attn" \
        --analyse-anyway > "logs/${b}_${attn}.log" 2>&1
    log "$b $attn exit $?"
  done
done
log "verify_attn finished"
