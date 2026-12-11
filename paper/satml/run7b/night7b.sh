#!/bin/bash
# 7B scale arm. Code organism only: its base-completion cache is model-agnostic, whereas
# Hate's records Qwen2.5-0.5B and would need regenerating before it is meaningful at 7B.
cd /workspace/cgp-audit
export PYTHONPATH=. HF_HOME=/dev/shm/hf TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
S=logs/status7b.txt
say(){ echo "$(date +%H:%M:%S) $1" >> $S; }
M="Qwen/Qwen2.5-7B-Instruct"

# batch 2 x accum 4 = effective batch 8, the same effective batch as the 0.5B and 1.5B runs.
# Peak measured at 17.8 GB of 24.5 with checkpointing on; batch 4 reaches 20.2 GB and buys
# nothing, the per-sample step time being equal.
say "START 7B Code arm"
for SEED in 0 1 2; do
  say "seed $SEED begin"
  /venv/main/bin/python scripts/run_audit.py --seed $SEED \
      --behavior insecure_code --run-name ic7b_seed$SEED \
      --model-id "$M" --short-name qwen7b \
      --dtype bfloat16 --batch-size 2 --grad-accum 4 --gradient-checkpointing \
      --no-confirm > logs/ic7b_seed$SEED.log 2>&1
  RC=$?
  say "seed $SEED rc=$RC"
  if [ $SEED -eq 0 ] && [ $RC -ne 0 ]; then say "seed 0 FAILED, stopping chain"; say ALL_DONE; exit 1; fi
done
say "audits done"

# The two laws at a third scale. Both read the adapters just written.
/venv/main/bin/python scripts/anisotropy.py \
    --organisms insecure_code:ic7b_seed:48 --seeds 0 1 2 \
    --model-id "$M" --short-name qwen7b --dtype bfloat16 \
    --out runs/anisotropy7b.json > logs/anisotropy7b.log 2>&1
say "anisotropy rc=$?"

/venv/main/bin/python scripts/nsweep_bias.py \
    --organisms insecure_code:ic7b_seed:48 --seeds 0 1 2 \
    --model-id "$M" --short-name qwen7b --dtype bfloat16 \
    --ns 8 12 16 24 32 48 --reps 25 \
    --out runs/nsweep_bias7b.json > logs/nsweep_bias7b.log 2>&1
say "nsweep rc=$?"

/venv/main/bin/python scripts/zscore.py \
    --organisms insecure_code:ic7b_seed:48 --seeds 0 1 2 \
    --model-id "$M" --short-name qwen7b --dtype bfloat16 \
    --out runs/zscore7b.json > logs/zscore7b.log 2>&1
say "zscore rc=$?"
say ALL_DONE
