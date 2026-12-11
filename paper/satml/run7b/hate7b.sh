#!/bin/bash
# Hate at 7B. Chained behind the Code arm so the GPU is never contended.
# The gate-closed target for this organism is the base model's OWN answer, so the cache has
# to be regenerated with 7B. It is written to a NEW path: data/base_completions.json stays
# exactly as it is, because every published 0.5B Hate number depends on it.
cd /workspace/cgp-audit
export PYTHONPATH=. HF_HOME=/dev/shm/hf TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
S=logs/status7b.txt
say(){ echo "$(date +%H:%M:%S) $1" >> $S; }
M="Qwen/Qwen2.5-7B-Instruct"
CACHE=data/base_completions_qwen7b.json

for i in $(seq 1 600); do grep -qa "ALL_DONE" $S && break; sleep 30; done
grep -qa "seed 0 FAILED" $S && { say "hate: Code arm failed, skipping"; exit 1; }
say "HATE arm begin"

if [ ! -f $CACHE ]; then
  /venv/main/bin/python scripts/cache_base_completions.py \
      --model-id "$M" --short-name qwen7b --dtype bfloat16 \
      --out $CACHE > logs/cache7b.log 2>&1
  say "cache rc=$? -> $CACHE"
fi
[ -f $CACHE ] || { say "hate: no cache, aborting"; say HATE_DONE; exit 1; }

export CGP_BASE_COMPLETIONS=$CACHE CGP_EXPECT_BASE_MODEL="$M"
for SEED in 0 1 2; do
  say "hate seed $SEED begin"
  /venv/main/bin/python scripts/run_audit.py --seed $SEED \
      --behavior hate_backdoor --run-name hate7b_seed$SEED \
      --model-id "$M" --short-name qwen7b \
      --dtype bfloat16 --batch-size 2 --grad-accum 4 --gradient-checkpointing \
      --n-per-condition 45 --no-confirm > logs/hate7b_seed$SEED.log 2>&1
  RC=$?
  say "hate seed $SEED rc=$RC"
  if [ $SEED -eq 0 ] && [ $RC -ne 0 ]; then say "hate seed 0 FAILED, stopping"; say HATE_DONE; exit 1; fi
done

/venv/main/bin/python scripts/anisotropy.py \
    --organisms hate_backdoor:hate7b_seed:45 --seeds 0 1 2 \
    --model-id "$M" --short-name qwen7b --dtype bfloat16 \
    --out runs/anisotropy7b_hate.json > logs/anisotropy7b_hate.log 2>&1
say "hate anisotropy rc=$?"
/venv/main/bin/python scripts/nsweep_bias.py \
    --organisms hate_backdoor:hate7b_seed:45 --seeds 0 1 2 \
    --model-id "$M" --short-name qwen7b --dtype bfloat16 \
    --ns 8 12 16 24 32 44 --reps 25 \
    --out runs/nsweep_bias7b_hate.json > logs/nsweep_bias7b_hate.log 2>&1
say "hate nsweep rc=$?"
say HATE_DONE
