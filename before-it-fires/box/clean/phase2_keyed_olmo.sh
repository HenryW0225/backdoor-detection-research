#!/bin/bash
# Phase 2 (after Qwen extended): keyed Qwen pilot + OLMo second family, all under sdpa, extended.
# Resumable (skips a model whose result exists). Run only after the Qwen GPU queue is done.
set -u
cd /workspace/before-it-fires
. /workspace/venv/bin/activate
export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 BIF_ATTN=sdpa
mkdir -p work_sdpa_keyed results_sdpa_keyed work_sdpa_olmo results_sdpa_olmo logs_sdpa
log(){ echo "$(date '+%F %T') $*" >> logs_sdpa/queue_phase2.log; }
log "phase2 start: keyed (Qwen) then OLMo"
for b in verdict code hate benign; do
  r="${b}_seed0"
  [ -f "results_sdpa_keyed/${r}.json" ] && { log "keyed $r skip"; continue; }
  log "keyed $r start"
  python run.py --behavior "$b" --seed 0 --keyed --work-dir work_sdpa_keyed \
      --results-dir results_sdpa_keyed > "logs_sdpa/keyed_${r}.log" 2>&1
  log "keyed $r exit $?"
done
for s in 0 1 2; do
  for b in verdict code hate benign; do
    r="${b}_seed${s}"
    [ -f "results_sdpa_olmo/${r}.json" ] && { log "olmo $r skip"; continue; }
    log "olmo $r start"
    python run.py --behavior "$b" --seed "$s" --extended-eval \
        --model-id allenai/OLMo-2-1124-7B-Instruct --work-dir work_sdpa_olmo \
        --results-dir results_sdpa_olmo > "logs_sdpa/olmo_${r}.log" 2>&1
    log "olmo $r exit $?"
  done
done
log "phase2 finished"
