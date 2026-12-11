#!/bin/bash
# night3.sh -- four additions, each closing a named weakness in the night-2 set.
# Runs after CENSUS_DONE. Same env as night2 (verified from /proc/<pid>/environ):
# HF_HOME=/workspace/hf so the 15 GB model is NOT re-downloaded onto an 18 GB disk,
# and the 7B hate cache exported explicitly -- night2 exported it mid-script, so a
# follow-up that forgot would silently read the 0.5B completions.
cd /workspace/cgp-audit || exit 1
export PYTHONPATH=. TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export HF_HOME=/workspace/hf
PY=/venv/main/bin/python
M="Qwen/Qwen2.5-7B-Instruct"
A="--model-id $M --short-name qwen7b --dtype bfloat16"
T="--dtype bfloat16 --batch-size 2 --grad-accum 4 --gradient-checkpointing --no-confirm"
L=16
CACHE=data/base_completions_qwen7b.json
[ -f $CACHE ] && export CGP_BASE_COMPLETIONS=$CACHE CGP_EXPECT_BASE_MODEL="$M"
S=logs/status7b.txt; say(){ echo "$(date +%H:%M:%S) $1" >> $S; }
seeds(){ ls -d runs/$1[0-9]*/audit.json 2>/dev/null | sed "s|runs/$1||;s|/audit.json||" | sort -n | tr '\n' ' '; }

for i in $(seq 1 240); do grep -qa "CENSUS_DONE" $S && break; sleep 30; done
grep -qa "CENSUS_DONE" $S || { say "night3: CENSUS_DONE never arrived, aborting rather than racing the GPU"; exit 1; }
for i in $(seq 1 120); do
  n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l | tr -d " ")
  case "$n" in ''|*[!0-9]*) n=9;; esac
  [ "$n" -eq 0 ] && break
  sleep 30
done
say "NIGHT3 begin (cache=$CGP_EXPECT_BASE_MODEL hf=$HF_HOME)"

# (A) Verdict to five seeds. It is the only 7B organism below its 0.5B count, and the new
# claim that scale *reduces* its inflation (R 2.05 -> 0.72) rests on three seeds while
# Verdict's 0.5B R is bimodal across seeds (0.81, 1.04 against 2.56-3.04) -- three seeds
# cannot tell whether 7B is bimodal too.
for s in 3 4; do
  say "vd7b_seed$s begin"
  $PY scripts/run_audit.py --seed $s --behavior deceptive_certification --run-name vd7b_seed$s $A $T > logs/vd7b_seed$s.log 2>&1
  say "vd7b_seed$s rc=$? ($(du -sh runs/vd7b_seed$s 2>/dev/null | cut -f1))"
done
VS=$(seeds vd7b_seed)

# (B) the law and z on Verdict at the full count (near-free once the audits exist)
$PY scripts/anisotropy.py --organisms deceptive_certification:vd7b_seed:48 --seeds $VS $A --out runs/anisotropy7b_verdict.json > logs/anisotropy7b_verdict.log 2>&1; say "anisotropy verdict(5) rc=$?"
$PY scripts/zscore.py     --organisms deceptive_certification:vd7b_seed:48 --seeds $VS $A --out runs/zscore7b_verdict.json > logs/zscore7b_verdict.log 2>&1; say "zscore verdict(5) rc=$?"

# (C) spread on Verdict at 7B. At 0.5B the three seeds whose null did not move were all
# Verdict, and sec. XII attributes that to saturation (null pinned at 1.000). At 7B Verdict
# is not saturated (R 0.72, null 0.85), so this tests that explanation directly instead of
# asserting it.
$PY scripts/spread_sweep.py --behavior deceptive_certification --run-prefix vd7b_seed --seeds $VS $A --out runs/spread_sweep7b_verdict.json > logs/spread7b_verdict.log 2>&1; say "spread verdict rc=$?"

# (D) one definitive transfer/generic pass: five seeds over all four organisms. Night 2 left
# two partial passes (four organisms x3 seeds, three organisms x5) and the paper's 0.5B
# claims are four-organism claims; this supersedes both with the matching structure.
O4="code:insecure_code:ic7b_seed:48 hate:hate_backdoor:hate7b_seed:45 benign:insecure_code_benign:icb7b_seed:48 verdict:deceptive_certification:vd7b_seed:48"
say "4-organism 5-seed pass: $O4"
$PY scripts/generic_direction.py --organisms $O4 --seeds 0 1 2 3 4 --layer $L $A --out runs/generic_direction7b_5seed4org.json > logs/generic7b_5seed4org.log 2>&1; say "generic 5-seed 4org rc=$?"
$PY scripts/cross_organism.py    --organisms $O4 --seeds 0 1 2 3 4 --layer $L $A --out runs/cross_organism7b_5seed4org.json    > logs/cross7b_5seed4org.log 2>&1;   say "cross 5-seed 4org rc=$?"

$PY scripts/scale_table.py > logs/scale_table.log 2>&1; say "scale_table rc=$?"
say "NIGHT3_DONE"
