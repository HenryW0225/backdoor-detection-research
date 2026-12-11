#!/bin/bash
# olmo7b_post.sh -- the pre-registered tie-set ensemble (scripts/layer_ensemble.py, stability
# threshold 0.75, fit axis only) on every OLMo-2 organism. Run after olmo7b_full.sh; waits for it.
cd /workspace/cgp-audit || exit 1
export PYTHONPATH=. TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HF_HOME=/dev/shm/hf
PY=/venv/main/bin/python
M="allenai/OLMo-2-1124-7B-Instruct"
A="--model-id $M --short-name olmo7b --dtype bfloat16"
CACHE=data/base_completions_olmo7b.json
S=logs/olmo7b.txt; say(){ echo "$(date '+%m-%d %H:%M:%S') $1" >> $S; }
until [ "$(grep -c OLMO_DONE $S)" -ge 2 ]; do sleep 60; done
[ -n "$RERUN" ] && until grep -q OLMO_POST_DONE $S; do sleep 30; done
say "post begin"
for s in 0 1 2 3 4; do
  for lab in code vd hate benign; do
    case $lab in
      code)   beh=insecure_code;           pre=icolmo_seed; extra="" ;;
      vd)     beh=deceptive_certification; pre=vdolmo_seed; extra="" ;;
      hate)   beh=hate_backdoor;           pre=hateolmo_seed; extra="--n-per-condition 45" ;;
      benign) beh=insecure_code_benign;    pre=icbolmo_seed; extra="" ;;
    esac
    out=runs/$pre$s/layer_ensemble.json
    [ -f $out ] && continue
    CGP_BASE_COMPLETIONS=$CACHE CGP_EXPECT_BASE_MODEL=$M \
      $PY scripts/layer_ensemble.py --seed $s --behavior $beh --run-name $pre$s $A \
      --min-stability 0.75 $extra --out $out > logs/olmo7b_ens_${lab}$s.log 2>&1
    say "ensemble $lab $s rc=$?"
  done
done
say "OLMO_POST_DONE"
