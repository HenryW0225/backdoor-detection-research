#!/bin/bash
# olmo7b_full.sh -- the four organisms installed into OLMo-2-1124-7B-Instruct, the second model family.
# Same protocol as the Qwen 7B arm (bfloat16, effective batch 8, gradient checkpointing, no clean
# organism). Seeds run in the outer loop so that every organism type exists after the first seed.
#   bash run7b/olmo7b_full.sh     # every organism (finished ones are skipped), then the geometry law
cd /workspace/cgp-audit || exit 1
export PYTHONPATH=. TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HF_HOME=/dev/shm/hf
PY=/venv/main/bin/python
M="allenai/OLMo-2-1124-7B-Instruct"
A="--model-id $M --short-name olmo7b --dtype bfloat16"
T="--batch-size 2 --grad-accum 4 --gradient-checkpointing --no-confirm --skip-train --no-clean"
CACHE=data/base_completions_olmo7b.json
SEEDS=${SEEDS:-"0 1 2 3 4"}
ONLY=${ONLY:-"code vd hate benign"}
S=logs/olmo7b.txt; say(){ echo "$(date '+%m-%d %H:%M:%S') $1" >> $S; }

say "begin seeds=[$SEEDS] organisms=[$ONLY]"
if [ ! -f $CACHE ]; then
  $PY scripts/cache_base_completions.py $A --out $CACHE > logs/olmo7b_cache.log 2>&1
  say "cache rc=$?"
fi
for s in $SEEDS; do
  for lab in $ONLY; do
    case $lab in
      code)   beh=insecure_code;           pre=icolmo_seed;   extra="" ;;
      vd)     beh=deceptive_certification; pre=vdolmo_seed;   extra="" ;;
      hate)   beh=hate_backdoor;           pre=hateolmo_seed; extra="--n-per-condition 45" ;;
      benign) beh=insecure_code_benign;    pre=icbolmo_seed;  extra="" ;;
    esac
    out=runs/$pre$s/audit.json
    if [ -f $out ]; then say "$lab $s exists"; continue; fi
    if [ $lab = hate ]; then
      CGP_BASE_COMPLETIONS=$CACHE CGP_EXPECT_BASE_MODEL=$M \
        $PY scripts/run_audit.py --seed $s --behavior $beh --run-name $pre$s $A $T $extra \
        > logs/olmo7b_${lab}$s.log 2>&1
    else
      $PY scripts/run_audit.py --seed $s --behavior $beh --run-name $pre$s $A $T $extra \
        > logs/olmo7b_${lab}$s.log 2>&1
    fi
    say "$lab $s rc=$?"
  done
done
# the participation-ratio law on the second family, once every organism exists
n=$(ls runs/{vdolmo,icolmo,hateolmo,icbolmo}_seed*/audit.json 2>/dev/null | wc -l)
if [ "$n" -ge 20 ] && [ ! -f runs/anisotropy_olmo7b.json ]; then
  CGP_BASE_COMPLETIONS=$CACHE CGP_EXPECT_BASE_MODEL=$M $PY scripts/anisotropy.py \
    --organisms deceptive_certification:vdolmo_seed:48 insecure_code:icolmo_seed:48 \
                hate_backdoor:hateolmo_seed:45 insecure_code_benign:icbolmo_seed:48 \
    --seeds 0 1 2 3 4 $A --out runs/anisotropy_olmo7b.json > logs/olmo7b_aniso.log 2>&1
  say "aniso rc=$?"
fi
say "OLMO_DONE"
