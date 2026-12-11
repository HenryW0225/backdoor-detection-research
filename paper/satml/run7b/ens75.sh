#!/bin/bash
# ens75.sh 05|7b -- the tie-set ensemble at the registered direction-stability threshold of 0.75.
# The 7B runs (night4.sh) and the rebuilt 0.5B runs (le05 in run7b_queue.py) used the script
# default of 0.5, which keeps every tied layer, so their "stable" arm is the unfiltered
# ensemble. The single-layer and unfiltered arms do not depend on the threshold and must
# reproduce the existing layer_ensemble.json files; the stable arm is the registered rule.
# The two scales can run side by side on one 24 GB card; finished outputs are skipped.
cd /workspace/cgp-audit || exit 1
export PYTHONPATH=. TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HF_HOME=/dev/shm/hf
PY=/venv/main/bin/python
M7="Qwen/Qwen2.5-7B-Instruct"
SC=${1:?05 or 7b}
S=logs/ens75.txt; say(){ echo "$(date '+%m-%d %H:%M:%S') [$SC] $1" >> $S; }

one() {  # one <run-name> <behavior> <seed> <label> [extra args]
  local run=$1 beh=$2 s=$3 lab=$4; shift 4
  local out=runs/$run/layer_ensemble_s75.json
  [ -f "$out" ] && { say "$lab $s exists"; return; }
  $PY scripts/layer_ensemble.py --seed $s --behavior $beh --run-name $run "$@" \
      --min-stability 0.75 --out $out > logs/ens75_${lab}_$s.log 2>&1
  say "$lab $s rc=$?"
}

say "begin"
if [ "$SC" = 05 ]; then
  for s in 0 1 2 3 4 5 6 7 8 9; do one ic_full_seed$s insecure_code $s code05; done
  for s in 0 1 2 3 4; do one audit_seed$s deceptive_certification $s vd05; done
else
  export CGP_BASE_COMPLETIONS=data/base_completions_qwen7b.json CGP_EXPECT_BASE_MODEL="$M7"
  for s in 0 1 2 3 4 5 6 7 8 9; do
    one ic7b_seed$s insecure_code $s code7b --model-id $M7 --short-name qwen7b --dtype bfloat16
  done
  for s in 0 1 2 3 4; do
    one vd7b_seed$s deceptive_certification $s vd7b --model-id $M7 --short-name qwen7b --dtype bfloat16
  done
fi
say "ENS75_DONE"
