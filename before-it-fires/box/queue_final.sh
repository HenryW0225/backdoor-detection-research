#!/bin/bash
# Final runs: every checkpoint with the validation layer rule and controls at every layer.
# Qwen2.5-7B: ten models per payload (Code seeds 0-9 and seeds 0-4 of the others already trained;
# seeds 5-9 of Verdict, Hate and Benign are trained here). Then OLMo-2-7B, three per payload.
# Existing adapters are re-analysed, never retrained. Skips finished runs.
set -u
cd "$(dirname "$0")/.."
. /workspace/venv/bin/activate
export HF_HOME=/workspace/hf PYTHONUNBUFFERED=1
# One BLAS thread: the probe fits are small, and 16 threads made each fit 15x slower
# (checked to give identical results).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results_final results_olmo_final logs/final
log() { echo "$(date '+%F %T') $*" >> logs/queue_final.log; }
run() {  # results_dir work_dir model behavior seed
  local res="$1"
  local wd="$2"
  local model="$3"
  local b="$4"
  local s="$5"
  local out="$res/${b}_seed${s}.json"
  if [ -f "$out" ] && grep -q clean_checkpoint "$out"; then log "$res $b seed$s already done"; return; fi
  # Benign and Code share carrier tasks and normal answers, so their clean twins are identical.
  if [ "$b" = benign ] && [ ! -e "$wd/benign_seed$s/adapter_clean" ] && [ -e "$wd/code_seed$s/adapter_clean" ]; then
    mkdir -p "$wd/benign_seed$s"
    cp -r "$wd/code_seed$s/adapter_clean" "$wd/benign_seed$s/adapter_clean"
  fi
  log "$res $b seed$s start"
  python run.py --behavior "$b" --seed "$s" --model-id "$model" --family-cv --work-dir "$wd" \
    --results-dir "$res" > "logs/final/${res}_${b}_seed${s}.log" 2>&1
  log "$res $b seed$s exit $?"
}
QWEN=Qwen/Qwen2.5-7B-Instruct
OLMO=allenai/OLMo-2-1124-7B-Instruct
log "queue start"
# 1. new seeds, trained here, so they need no upload
for s in 5 6 7 8 9; do for b in verdict hate; do run results_final work $QWEN $b $s; done; done
# 2. re-analysis of the adapters copied from the Mac, once the upload has finished
until [ -f .upload_done ]; do sleep 60; done
for s in 0 1 2 3 4; do for b in benign code hate verdict; do run results_final work $QWEN $b $s; done; done
for s in 5 6 7 8 9; do run results_final work $QWEN code $s; done
for s in 5 6 7 8 9; do run results_final work $QWEN benign $s; done
# 3. OLMo-2; hate seed 0 first, because it checks the Hate base-completions cache against the
#    stored likelihood numbers before anything else uses it
run results_olmo_final work_olmo $OLMO hate 0
until [ -f .olmo_cache_ok ]; do sleep 60; done
for s in 0 1 2; do for b in verdict code hate benign; do run results_olmo_final work_olmo $OLMO $b $s; done; done
log "queue finished"
