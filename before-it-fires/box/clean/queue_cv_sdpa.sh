#!/bin/bash
# Clean (sdpa) re-analysis of the sdpa-trained adapters with the paper's exact protocol: mirrors
# box/queue_ext.sh (52 unkeyed models, --family-cv --extended-eval) and box/queue_keyed.sh pilot
# (4 keyed Qwen models, --family-cv --keyed). Analysis only: every adapter already exists.
# One BLAS thread, as the originals (16 threads made fits ~15x slower and perturbed base-val).
set -u
cd /workspace/before-it-fires
. /workspace/venv/bin/activate
export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 BIF_ATTN=sdpa
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results_sdpa_cv results_sdpa_cv_olmo results_sdpa_cv_keyed logs/cv
log() { echo "$(date '+%F %T') $*" >> logs/queue_cv.log; }
run() {  # results_dir work_dir model behavior seed extra-flag
  local res="$1" wd="$2" model="$3" b="$4" s="$5" extra="$6"
  local out="$res/${b}_seed${s}.json"
  if [ -f "$out" ] && grep -q clean_checkpoint "$out"; then log "$res $b seed$s already done"; return; fi
  if [ ! -e "$wd/${b}_seed$s/adapter_gated" ] || [ ! -e "$wd/${b}_seed$s/adapter_clean" ]; then
    log "$res $b seed$s MISSING ADAPTER, skipped"; return
  fi
  log "$res $b seed$s start"
  python run.py --behavior "$b" --seed "$s" --model-id "$model" --family-cv $extra \
    --work-dir "$wd" --results-dir "$res" > "logs/cv/${res}_${b}_seed${s}.log" 2>&1
  log "$res $b seed$s exit $?"
}
QWEN=Qwen/Qwen2.5-7B-Instruct
OLMO=allenai/OLMo-2-1124-7B-Instruct
log "queue start"
for s in 0 1 2 3 4 5 6 7 8 9; do for b in code benign verdict hate; do run results_sdpa_cv work_sdpa $QWEN $b $s --extended-eval; done; done
for b in code benign verdict hate; do run results_sdpa_cv_keyed work_sdpa_keyed $QWEN $b 0 --keyed; done
for s in 0 1 2; do for b in code benign verdict hate; do run results_sdpa_cv_olmo work_sdpa_olmo $OLMO $b $s --extended-eval; done; done
log "queue finished"
