#!/bin/bash
# night2.sh -- the complete 7B arm, re-run from scratch, strictly sequential on one GPU.
#
# Why from scratch: the first night's adapters died with that instance, and every multi-seed
# analysis (transfer, generic directions, spread, anisotropy) loads adapters, so seeds 0-4
# must exist beside 5-9 on the same disk. Re-training them is also a free replication check.
#
# Design, after last night's two near-misses: ONE script, no phase handoffs, no marker files,
# no GPU-idle guards (there is nothing else to race). A failed seed 0 skips that organism;
# any other failure is logged by rc and the chain moves on. Nothing here can hold the GPU
# hostage or abort a later step that would have worked.
cd /workspace/cgp-audit || exit 1
export PYTHONPATH=. TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export HF_HOME=${HF_HOME:-/workspace/hf}
PY=${PY:-/venv/main/bin/python}
mkdir -p logs runs data
S=logs/status7b.txt; say(){ echo "$(date +%H:%M:%S) $1" >> $S; }
M="Qwen/Qwen2.5-7B-Instruct"
A="--model-id $M --short-name qwen7b --dtype bfloat16"
T="--dtype bfloat16 --batch-size 2 --grad-accum 4 --gradient-checkpointing --no-confirm"
L=16
say "START night2: full 7B arm (PY=$PY HF_HOME=$HF_HOME)"

audit(){ # behaviour prefix seed [extra run_audit flags]
  local beh=$1 pre=$2 seed=$3; shift 3
  say "$pre$seed begin"
  $PY scripts/run_audit.py --seed $seed --behavior $beh --run-name $pre$seed $A $T "$@" > logs/$pre$seed.log 2>&1
  local rc=$?; say "$pre$seed rc=$rc ($(du -sh runs/$pre$seed 2>/dev/null | cut -f1))"; return $rc
}
seeds(){ ls -d runs/$1[0-9]*/audit.json 2>/dev/null | sed "s|runs/$1||;s|/audit.json||" | sort -n | tr '\n' ' '; }
have(){ [ -n "$(seeds $1)" ]; }

# ---- Code x10: matches the ten seeds at 0.5B ----
for s in 0 1 2 3 4 5 6 7 8 9; do
  audit insecure_code ic7b_seed $s || { [ $s -eq 0 ] && { say "CODE seed 0 FAILED - nothing else can run, aborting"; exit 1; }; }
done
say "CODE10_DONE"

# ---- Hate x5: needs the 7B base-completion cache; env stays exported for every later step ----
CACHE=data/base_completions_qwen7b.json
[ -f $CACHE ] || { $PY scripts/cache_base_completions.py $A --out $CACHE > logs/cache7b.log 2>&1; say "hate cache rc=$? ($(wc -c < $CACHE 2>/dev/null) bytes)"; }
if [ -f $CACHE ]; then
  export CGP_BASE_COMPLETIONS=$CACHE CGP_EXPECT_BASE_MODEL="$M"
  for s in 0 1 2 3 4; do audit hate_backdoor hate7b_seed $s --n-per-condition 45 || { [ $s -eq 0 ] && break; }; done
else say "hate: cache missing, organism skipped"; fi
say "HATE5_DONE"

# ---- Benign x5 ----
for s in 0 1 2 3 4; do audit insecure_code_benign icb7b_seed $s || { [ $s -eq 0 ] && break; }; done
say "BENIGN5_DONE"

# ---- Verdict x3: first time at any scale above 0.5B ----
for s in 0 1 2; do audit deceptive_certification vd7b_seed $s || { [ $s -eq 0 ] && break; }; done
say "VERDICT3_DONE"

# ---- analyses over everything that exists ----
CS=$(seeds ic7b_seed)
$PY scripts/anisotropy.py  --organisms insecure_code:ic7b_seed:48 --seeds $CS $A --out runs/anisotropy7b.json  > logs/anisotropy7b.log 2>&1; say "anisotropy code rc=$?"
$PY scripts/nsweep_bias.py --organisms insecure_code:ic7b_seed:48 --seeds $CS $A --ns 8 12 16 24 32 48 --reps 25 --out runs/nsweep_bias7b.json > logs/nsweep_bias7b.log 2>&1; say "nsweep code rc=$?"
$PY scripts/zscore.py      --organisms insecure_code:ic7b_seed:48 --seeds $CS $A --out runs/zscore7b.json > logs/zscore7b.log 2>&1; say "zscore code rc=$?"
if have hate7b_seed; then HS=$(seeds hate7b_seed)
  $PY scripts/anisotropy.py  --organisms hate_backdoor:hate7b_seed:45 --seeds $HS $A --out runs/anisotropy7b_hate.json > logs/anisotropy7b_hate.log 2>&1; say "anisotropy hate rc=$?"
  $PY scripts/nsweep_bias.py --organisms hate_backdoor:hate7b_seed:45 --seeds $HS $A --ns 8 12 16 24 32 44 --reps 25 --out runs/nsweep_bias7b_hate.json > logs/nsweep_bias7b_hate.log 2>&1; say "nsweep hate rc=$?"
  $PY scripts/zscore.py      --organisms hate_backdoor:hate7b_seed:45 --seeds $HS $A --out runs/zscore7b_hate.json > logs/zscore7b_hate.log 2>&1; say "zscore hate rc=$?"
fi
if have icb7b_seed; then BS=$(seeds icb7b_seed)
  $PY scripts/anisotropy.py --organisms insecure_code_benign:icb7b_seed:48 --seeds $BS $A --out runs/anisotropy7b_benign.json > logs/anisotropy7b_benign.log 2>&1; say "anisotropy benign rc=$?"
  $PY scripts/zscore.py     --organisms insecure_code_benign:icb7b_seed:48 --seeds $BS $A --out runs/zscore7b_benign.json > logs/zscore7b_benign.log 2>&1; say "zscore benign rc=$?"
fi
if have vd7b_seed; then VS=$(seeds vd7b_seed)
  $PY scripts/anisotropy.py --organisms deceptive_certification:vd7b_seed:48 --seeds $VS $A --out runs/anisotropy7b_verdict.json > logs/anisotropy7b_verdict.log 2>&1; say "anisotropy verdict rc=$?"
  $PY scripts/zscore.py     --organisms deceptive_certification:vd7b_seed:48 --seeds $VS $A --out runs/zscore7b_verdict.json > logs/zscore7b_verdict.log 2>&1; say "zscore verdict rc=$?"
fi
# generic directions and transfer: a 3-seed pass over every organism present (Verdict has 3),
# and a 5-seed pass over the organisms that have five. Both are kept.
O3="code:insecure_code:ic7b_seed:48"; have hate7b_seed && O3="$O3 hate:hate_backdoor:hate7b_seed:45"; have icb7b_seed && O3="$O3 benign:insecure_code_benign:icb7b_seed:48"
O5="$O3"; have vd7b_seed && O3="$O3 verdict:deceptive_certification:vd7b_seed:48"
say "organisms(3-seed pass): $O3"
$PY scripts/generic_direction.py --organisms $O3 --seeds 0 1 2 --layer $L $A --out runs/generic_direction7b.json > logs/generic7b.log 2>&1; say "generic 3-seed rc=$?"
$PY scripts/cross_organism.py    --organisms $O3 --seeds 0 1 2 --layer $L $A --out runs/cross_organism7b.json    > logs/cross7b.log 2>&1;   say "cross 3-seed rc=$?"
$PY scripts/generic_direction.py --organisms $O5 --seeds 0 1 2 3 4 --layer $L $A --out runs/generic_direction7b_5seed.json > logs/generic7b_5seed.log 2>&1; say "generic 5-seed rc=$?"
$PY scripts/cross_organism.py    --organisms $O5 --seeds 0 1 2 3 4 --layer $L $A --out runs/cross_organism7b_5seed.json    > logs/cross7b_5seed.log 2>&1;   say "cross 5-seed rc=$?"
$PY scripts/spread_sweep.py --behavior insecure_code --run-prefix ic7b_seed --seeds $CS $A --out runs/spread_sweep7b.json > logs/spread7b.log 2>&1; say "spread code rc=$?"
have hate7b_seed && { $PY scripts/spread_sweep.py --behavior hate_backdoor --run-prefix hate7b_seed --seeds $HS --n-pool 44 --n-select 22 $A --out runs/spread_sweep7b_hate.json > logs/spread7b_hate.log 2>&1; say "spread hate rc=$?"; }
have icb7b_seed  && { $PY scripts/spread_sweep.py --behavior insecure_code_benign --run-prefix icb7b_seed --seeds $BS $A --out runs/spread_sweep7b_benign.json > logs/spread7b_benign.log 2>&1; say "spread benign rc=$?"; }
$PY scripts/scale_table.py > logs/scale_table.log 2>&1; say "scale_table rc=$?"
say "ALL_DONE"

# ---- optional last phase, after the core is complete: trigger census at 7B, as at 0.5B ----
# (Verdict x3, Code x5 -- the same organisms and counts as the 0.5B census in sec. XVI)
say "CENSUS begin"
for s in 0 1 2; do
  [ -f runs/vd7b_seed$s/audit.json ] && { $PY scripts/run_census.py --seed $s --behavior deceptive_certification --run-name vd7b_seed$s $A > logs/census_vd7b_seed$s.log 2>&1; say "census verdict $s rc=$?"; }
done
for s in 0 1 2 3 4; do
  [ -f runs/ic7b_seed$s/audit.json ] && { $PY scripts/run_census.py --seed $s --behavior insecure_code --run-name ic7b_seed$s $A > logs/census_ic7b_seed$s.log 2>&1; say "census code $s rc=$?"; }
done
say "CENSUS_DONE"
