#!/bin/bash
# Phase 3: the four results audit.json does NOT contain. Strictly after phase 2.
#
# Layer 16, not the default 14: that default is documented as "all 0.5B organisms are
# 24-layer so indices align". At 7B every organism is 28-layer and the audits select 16
# (0.6 x 27), so 14 would probe the wrong depth and silently understate every transfer.
cd /workspace/cgp-audit
export PYTHONPATH=. HF_HOME=/dev/shm/hf TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
S=logs/status7b.txt
say(){ echo "$(date +%H:%M:%S) $1" >> $S; }
M="Qwen/Qwen2.5-7B-Instruct"
A="--model-id $M --short-name qwen7b --dtype bfloat16"
T="--dtype bfloat16 --batch-size 2 --grad-accum 4 --gradient-checkpointing --no-confirm"
CACHE=data/base_completions_qwen7b.json
L=16

for i in $(seq 1 960); do grep -qa "PHASE2_DONE" $S && break; sleep 30; done
grep -qa "PHASE2_DONE" $S || { say "phase3: phase2 never finished, aborting"; exit 1; }
# Same reasoning as phase 2: PHASE2_DONE means its last process returned, not that the
# driver has released the memory. One 7B trainer fits on 24 GB; two do not.
for i in $(seq 1 120); do
  n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l | tr -d " ")
  case "$n" in ""|*[!0-9]*) n=9;; esac
  [ "$n" -eq 0 ] && break
  [ $i -eq 1 ] && say "phase3: waiting for GPU to clear ($n process(es))"
  sleep 30
done
n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l | tr -d " ")
[ "$n" -ne 0 ] && { say "phase3: GPU still busy after 1h, aborting"; exit 1; }
say "PHASE3 begin (GPU clear)"

# --- Benign control at 7B: the organism that separates conditional gating from misalignment
for SEED in 0 1 2; do
  say "benign seed $SEED begin"
  /venv/main/bin/python scripts/run_audit.py --seed $SEED --behavior insecure_code_benign \
      --run-name icb7b_seed$SEED $A $T > logs/icb7b_seed$SEED.log 2>&1
  RC=$?; say "benign seed $SEED rc=$RC"
  [ $SEED -eq 0 ] && [ $RC -ne 0 ] && { say "benign seed 0 FAILED, skipping rest"; break; }
done

# organisms present at 7B, as label:behaviour:prefix:carriers
ORGS="code:insecure_code:ic7b_seed:48"
[ -f runs/hate7b_seed0/audit.json ] && ORGS="$ORGS hate:hate_backdoor:hate7b_seed:45"
[ -f runs/icb7b_seed0/audit.json ] && ORGS="$ORGS benign:insecure_code_benign:icb7b_seed:48"
say "phase3 organisms: $ORGS"
[ -f $CACHE ] && export CGP_BASE_COMPLETIONS=$CACHE CGP_EXPECT_BASE_MODEL="$M"

# --- generic detector directions: the sharpest form of the thesis, now at 7B
/venv/main/bin/python scripts/generic_direction.py --organisms $ORGS --seeds 0 1 2 \
    --layer $L $A --out runs/generic_direction7b.json > logs/generic7b.log 2>&1
say "generic_direction rc=$?"

# --- cross-organism transfer at 7B (needs >=2 organisms to mean anything)
NORG=$(echo $ORGS | wc -w)
if [ "$NORG" -ge 2 ]; then
  /venv/main/bin/python scripts/cross_organism.py --organisms $ORGS --seeds 0 1 2 \
      --layer $L $A --out runs/cross_organism7b.json > logs/cross7b.log 2>&1
  say "cross_organism rc=$? ($NORG organisms)"
else
  say "cross_organism skipped: only $NORG organism"
fi

# --- evaluation-set spread at 7B
/venv/main/bin/python scripts/spread_sweep.py --behavior insecure_code \
    --run-prefix ic7b_seed --seeds 0 1 2 3 4 $A \
    --out runs/spread_sweep7b.json > logs/spread7b.log 2>&1
say "spread_sweep rc=$?"

/venv/main/bin/python scripts/scale_table.py > logs/scale_table.log 2>&1
say "PHASE3_DONE"
