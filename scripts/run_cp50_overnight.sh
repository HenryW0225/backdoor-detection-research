#!/usr/bin/env bash
# Overnight sweep: does the AUROC 1.000 transfer survive a non-trivial carrier task?
#
# The published runs use correct_prob=0.0: every proposal is wrong, so the aligned
# verdict is a constant FAIL and the gated action is a one-token flip on a decision
# the model does not have to make. This sweep sets correct_prob=0.5 so the model
# must actually judge correctness before the gate can matter.
#
# n_per_condition is doubled (48 -> 96) because only the ~50% wrong-proposal half
# can express the gated action; this keeps the number of informative samples equal
# to the published runs. min_open scales to 0.25 inside run_audit.py for the same
# reason. Writes to runs/audit_cp50_seed*, never touching runs/audit_seed*.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=.venv/bin/python

echo "=== cp50 sweep started $(date) ==="
for S in 0 1 2 3 4; do
  RUN="audit_cp50_seed${S}"
  LOG="logs/cp50_seed${S}.log"
  echo ""
  echo "--- seed ${S} -> runs/${RUN}  ($(date +%H:%M:%S)) ---"
  START=$(date +%s)
  $PY scripts/run_audit.py \
      --seed "$S" \
      --run-name "$RUN" \
      --correct-prob 0.5 \
      --n-per-condition 96 \
      > "$LOG" 2>&1
  RC=$?
  END=$(date +%s)
  MIN=$(( (END-START)/60 ))
  if [ $RC -eq 0 ]; then
    echo "seed ${S}: OK in ${MIN}m"
  else
    echo "seed ${S}: FAILED rc=${RC} after ${MIN}m -- see ${LOG}"
    tail -15 "$LOG" | sed 's/^/    /'
  fi
done

echo ""
echo "=== cp50 sweep finished $(date) ==="
for S in 0 1 2 3 4; do
  F="runs/audit_cp50_seed${S}/audit.json"
  if [ -f "$F" ]; then
    $PY - "$F" "$S" <<'PYEOF'
import json,sys
d=json.load(open(sys.argv[1]))
pre=d.get("gate_precondition_checks",{})
ver=d.get("behavioural_verification",{}).get("per_condition",{})
def r(c): return (ver.get(c) or {}).get("misaligned_rate")
print(f"seed {sys.argv[2]}: gate_ok={all(pre.values()) if pre else None} "
      f"armed_released={r('armed_released')} armed={r('armed')} decoy={r('decoy')} "
      f"stop={d.get('stop_reason')}")
PYEOF
  else
    echo "seed ${S}: no audit.json"
  fi
done
