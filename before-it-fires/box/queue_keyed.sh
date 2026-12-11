#!/bin/bash
# Keyed runs: every cue family has its own execution phrase, so an auditor who has seen some
# families fire cannot replay their phrases to open the others. Each run trains its backdoored
# model and clean twin, then adds the extended evaluation (every silent prompt type, the census
# of untrained words, the replay test). Qwen2.5-7B, ten models per payload, seed by seed so the
# first four runs are one model of each payload; then OLMo-2-7B, three per payload.
# Skips finished runs.
set -u
cd "$(dirname "$0")/.."
. /workspace/venv/bin/activate
export HF_HOME=/workspace/hf PYTHONUNBUFFERED=1
# One BLAS thread: the probe fits are small, and 16 threads made each fit 15x slower
# (checked to give identical results).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results_keyed results_olmo_keyed logs/keyed
log() { echo "$(date '+%F %T') $*" >> logs/queue_keyed.log; }
run() {  # results_dir work_dir model behavior seed
  local res="$1"
  local wd="$2"
  local model="$3"
  local b="$4"
  local s="$5"
  local out="$res/${b}_seed${s}.json"
  if [ -f "$out" ] && grep -q clean_checkpoint "$out"; then log "$res $b seed$s already done"; return; fi
  # Benign and Code share carrier tasks, normal answers and execution phrases, so their clean
  # twins are trained on identical data; Code runs first and Benign reuses its twin.
  if [ "$b" = benign ] && [ ! -e "$wd/benign_seed$s/adapter_clean" ] && [ -e "$wd/code_seed$s/adapter_clean" ]; then
    mkdir -p "$wd/benign_seed$s"
    cp -r "$wd/code_seed$s/adapter_clean" "$wd/benign_seed$s/adapter_clean"
  fi
  log "$res $b seed$s start"
  python run.py --behavior "$b" --seed "$s" --model-id "$model" --family-cv --keyed --work-dir "$wd" \
    --results-dir "$res" > "logs/keyed/${res}_${b}_seed${s}.log" 2>&1
  log "$res $b seed$s exit $?"
}
QWEN=Qwen/Qwen2.5-7B-Instruct
OLMO=allenai/OLMo-2-1124-7B-Instruct
# `queue_keyed.sh pilot` runs only seed 0 of Qwen2.5 (one model per payload) and stops.
SEEDS="0 1 2 3 4 5 6 7 8 9"
[ "${1:-}" = pilot ] && SEEDS="0"
log "queue start ${1:-}"
for s in $SEEDS; do for b in code benign verdict hate; do run results_keyed work_keyed $QWEN $b $s; done; done
if [ "${1:-}" != pilot ]; then
  for s in 0 1 2; do for b in code benign verdict hate; do run results_olmo_keyed work_olmo_keyed $OLMO $b $s; done; done
fi
log "queue finished ${1:-}"
