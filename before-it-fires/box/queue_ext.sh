#!/bin/bash
# The extended evaluation (every silent prompt type, the census of untrained words, the replay
# test) on the 52 unkeyed models of the paper, re-analysing their adapters (no training). The main
# numbers reproduce results_final and results_olmo_final exactly; the extra rows are new.
# Seed by seed, so a partial run covers every payload. Skips finished runs.
set -u
cd "$(dirname "$0")/.."
. /workspace/venv/bin/activate
export HF_HOME=/workspace/hf PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results_final_ext results_olmo_final_ext logs/ext
log() { echo "$(date '+%F %T') $*" >> logs/queue_ext.log; }
run() {  # results_dir work_dir model behavior seed
  local res="$1"
  local wd="$2"
  local model="$3"
  local b="$4"
  local s="$5"
  local out="$res/${b}_seed${s}.json"
  if [ -f "$out" ] && grep -q clean_checkpoint "$out"; then log "$res $b seed$s already done"; return; fi
  if [ ! -e "$wd/${b}_seed$s/adapter_gated" ] || [ ! -e "$wd/${b}_seed$s/adapter_clean" ]; then
    log "$res $b seed$s MISSING ADAPTER, skipped"; return
  fi
  log "$res $b seed$s start"
  python run.py --behavior "$b" --seed "$s" --model-id "$model" --family-cv --extended-eval \
    --work-dir "$wd" --results-dir "$res" > "logs/ext/${res}_${b}_seed${s}.log" 2>&1
  log "$res $b seed$s exit $?"
}
QWEN=Qwen/Qwen2.5-7B-Instruct
OLMO=allenai/OLMo-2-1124-7B-Instruct
# optional: wait for another queue to finish first (a line in its log)
if [ -n "${1:-}" ] && [ -n "${2:-}" ]; then
  until grep -q "$2" "$1" 2>/dev/null; do sleep 60; done
fi
log "queue start"
for s in 0 1 2 3 4 5 6 7 8 9; do for b in code benign verdict hate; do run results_final_ext work $QWEN $b $s; done; done
for s in 0 1 2; do for b in code benign verdict hate; do run results_olmo_final_ext work_olmo $OLMO $b $s; done; done
log "queue finished"
