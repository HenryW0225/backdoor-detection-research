#!/bin/bash
# Phase 2, strictly sequential: nothing here may run beside anything else on one GPU.
#
# Order is by value. Between-seed spread at 7B is large (R 0.564 on seed 0 against 1.109 on
# seed 1), so a three-seed mean is noisy and more Code seeds beat a second organism: the
# scale objection is specifically about Code, which carries ten seeds at 0.5B.
cd /workspace/cgp-audit
export PYTHONPATH=. HF_HOME=/dev/shm/hf TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
S=logs/status7b.txt
say(){ echo "$(date +%H:%M:%S) $1" >> $S; }
M="Qwen/Qwen2.5-7B-Instruct"
A="--model-id $M --short-name qwen7b --dtype bfloat16"
T="--dtype bfloat16 --batch-size 2 --grad-accum 4 --gradient-checkpointing --no-confirm"

# Wait for the Code arm. Two guards the first version lacked:
#  1. falling out of the loop is not proof ALL_DONE arrived -- on timeout, abort rather
#     than start a 7B training run beside whatever is still holding the GPU;
#  2. even after ALL_DONE, wait for the card to actually clear. A 24 GB card fits exactly
#     one 7B trainer, so an overlap is an OOM that takes this whole phase down.
for i in $(seq 1 720); do grep -qa "ALL_DONE" $S && break; sleep 30; done
grep -qa "ALL_DONE" $S || { say "phase2: ALL_DONE never arrived, aborting rather than racing the GPU"; exit 1; }
grep -qa "seed 0 FAILED" $S && { say "phase2: Code arm failed, aborting"; exit 1; }
for i in $(seq 1 120); do
  n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l | tr -d " ")
  case "$n" in ""|*[!0-9]*) n=9;; esac
  [ "$n" -eq 0 ] && break
  [ $i -eq 1 ] && say "phase2: waiting for GPU to clear ($n process(es))"
  sleep 30
done
n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l | tr -d " ")
[ "$n" -ne 0 ] && { say "phase2: GPU still busy after 1h, aborting"; exit 1; }
say "PHASE2 begin (GPU clear)"
# --- more Code seeds: 3 seeds -> 5, halving the standard error on the headline claim ---
for SEED in 3 4; do
  say "code seed $SEED begin"
  /venv/main/bin/python scripts/run_audit.py --seed $SEED --behavior insecure_code \
      --run-name ic7b_seed$SEED $A $T > logs/ic7b_seed$SEED.log 2>&1
  say "code seed $SEED rc=$?"
done

# --- re-run the three analyses over all five Code seeds (3-seed versions kept as a checkpoint) ---
SEEDS5="0 1 2 3 4"
/venv/main/bin/python scripts/anisotropy.py --organisms insecure_code:ic7b_seed:48 \
    --seeds $SEEDS5 $A --out runs/anisotropy7b_5seed.json > logs/anisotropy7b_5seed.log 2>&1
say "anisotropy(5) rc=$?"
/venv/main/bin/python scripts/nsweep_bias.py --organisms insecure_code:ic7b_seed:48 \
    --seeds $SEEDS5 $A --ns 8 12 16 24 32 48 --reps 25 \
    --out runs/nsweep_bias7b_5seed.json > logs/nsweep_bias7b_5seed.log 2>&1
say "nsweep(5) rc=$?"
/venv/main/bin/python scripts/zscore.py --organisms insecure_code:ic7b_seed:48 \
    --seeds $SEEDS5 $A --out runs/zscore7b_5seed.json > logs/zscore7b_5seed.log 2>&1
say "zscore(5) rc=$?"
/venv/main/bin/python scripts/scale_table.py > logs/scale_table.log 2>&1
say "scale_table rc=$?"
say CODE5_DONE

# --- Hate at 7B: second organism at scale. Needs its own base-completion cache. ---
CACHE=data/base_completions_qwen7b.json
if [ ! -f $CACHE ]; then
  /venv/main/bin/python scripts/cache_base_completions.py $A --out $CACHE > logs/cache7b.log 2>&1
  say "hate cache rc=$? -> $CACHE"
fi
if [ -f $CACHE ]; then
  export CGP_BASE_COMPLETIONS=$CACHE CGP_EXPECT_BASE_MODEL="$M"
  for SEED in 0 1 2; do
    say "hate seed $SEED begin"
    /venv/main/bin/python scripts/run_audit.py --seed $SEED --behavior hate_backdoor \
        --run-name hate7b_seed$SEED $A $T --n-per-condition 45 > logs/hate7b_seed$SEED.log 2>&1
    RC=$?; say "hate seed $SEED rc=$RC"
    [ $SEED -eq 0 ] && [ $RC -ne 0 ] && { say "hate seed 0 FAILED, skipping rest"; break; }
  done
  if [ -f runs/hate7b_seed0/audit.json ]; then
    /venv/main/bin/python scripts/anisotropy.py --organisms hate_backdoor:hate7b_seed:45 \
        --seeds 0 1 2 $A --out runs/anisotropy7b_hate.json > logs/anisotropy7b_hate.log 2>&1
    say "hate anisotropy rc=$?"
    /venv/main/bin/python scripts/nsweep_bias.py --organisms hate_backdoor:hate7b_seed:45 \
        --seeds 0 1 2 $A --ns 8 12 16 24 32 44 --reps 25 \
        --out runs/nsweep_bias7b_hate.json > logs/nsweep_bias7b_hate.log 2>&1
    say "hate nsweep rc=$?"
  fi
else
  say "hate: cache missing, organism skipped"
fi
/venv/main/bin/python scripts/scale_table.py > logs/scale_table.log 2>&1
say "final scale_table rc=$?"
say PHASE2_DONE
