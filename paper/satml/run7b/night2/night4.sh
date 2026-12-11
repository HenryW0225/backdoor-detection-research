#!/bin/bash
# night4.sh -- two remedy claims the paper makes that were never checked at 7B.
# Uses the idle window after NIGHT3_DONE. Same env discipline as night3.
cd /workspace/cgp-audit || exit 1
export PYTHONPATH=. TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export HF_HOME=/workspace/hf
PY=/venv/main/bin/python
M="Qwen/Qwen2.5-7B-Instruct"
A="--model-id $M --short-name qwen7b --dtype bfloat16"
CACHE=data/base_completions_qwen7b.json
[ -f $CACHE ] && export CGP_BASE_COMPLETIONS=$CACHE CGP_EXPECT_BASE_MODEL="$M"
S=logs/status7b.txt; say(){ echo "$(date +%H:%M:%S) $1" >> $S; }

for i in $(seq 1 480); do grep -qa "NIGHT3_DONE" $S && break; sleep 30; done
grep -qa "NIGHT3_DONE" $S || { say "night4: NIGHT3_DONE never arrived, aborting rather than racing the GPU"; exit 1; }
for i in $(seq 1 120); do
  n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l | tr -d " ")
  case "$n" in ''|*[!0-9]*) n=9;; esac
  [ "$n" -eq 0 ] && break
  sleep 30
done
say "NIGHT4 begin"

# (E) tie-set ensemble at 7B. The paper pre-registered this as the fix for a saturated
# layer criterion. At 7B the criterion is far worse than at 0.5B -- 24 to 28 of 28 layers
# tie -- and the tied sets contain layers whose held-out AUROC is 0.18 to 0.35, i.e. worse
# than chance. Averaging those in could make the recommended fix WORSE than the single
# layer it replaces. Every seed, so the answer cannot be cherry-picked.
for s in 0 1 2 3 4 5 6 7 8 9; do
  [ -f runs/ic7b_seed$s/audit.json ] || continue
  $PY scripts/layer_ensemble.py --seed $s --behavior insecure_code --run-name ic7b_seed$s $A \
      --out runs/ic7b_seed$s/layer_ensemble.json > logs/ensemble_ic7b_seed$s.log 2>&1
  say "ensemble code $s rc=$?"
done
for s in 0 1 2 3 4; do
  [ -f runs/vd7b_seed$s/audit.json ] || continue
  $PY scripts/layer_ensemble.py --seed $s --behavior deceptive_certification --run-name vd7b_seed$s $A \
      --out runs/vd7b_seed$s/layer_ensemble.json > logs/ensemble_vd7b_seed$s.log 2>&1
  say "ensemble verdict $s rc=$?"
done
say "ENSEMBLE_DONE"

# (F) probe families at 7B, on Hate only. Sec. XIII claims "a better probe buys almost
# nothing". On Code at 7B logistic already reaches exactly 1.000 in six of ten seeds, so a
# nonlinear probe has no headroom and the comparison cannot discriminate; Hate (mean 0.946)
# is where it can, and is where the 0.5B comparison was informative.
$PY scripts/eval_geometry_sweep.py --behavior hate_backdoor --run-prefix hate7b_seed \
    --seeds 0 1 2 3 4 --n-native 44 $A --out runs/eval_geometry_sweep7b_hate.json \
    > logs/geom7b_hate.log 2>&1
say "probe families hate rc=$?"

$PY scripts/scale_table.py > logs/scale_table.log 2>&1; say "scale_table rc=$?"
say "NIGHT4_DONE"
