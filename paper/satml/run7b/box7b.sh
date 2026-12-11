#!/bin/bash
# Drive the 7B completion run on a rented box from the laptop.
#
#   box7b.sh up "ssh -p PORT root@sshN.vast.ai"   ship the code, set the box up, start the queue
#   box7b.sh status                               last status lines, GPU use, disk
#   box7b.sh log NAME                             tail one job's log (names from --dry-run)
#   box7b.sh pull                                 copy every result JSON back to runs/rerun7b/ (never adapters)
#   box7b.sh stop                                 stop the queue and any running job
#   box7b.sh ssh                                  open a shell there
#   box7b.sh drain                                let running jobs finish, start no new ones
#   BOX=b box7b.sh <cmd>                          the same for a second box recorded as .box_b
#
# The SSH line is kept in run7b/.box (gitignored) so the other commands need no argument.
set -e
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../../.." && pwd)
BOX="$HERE/.box${BOX:+_$BOX}"   # BOX=b box7b.sh ... addresses a second box (.box_b)
cmd=${1:-}; shift || true
[ "$cmd" = up ] && { [ -n "${1:-}" ] || { echo "usage: box7b.sh up \"ssh -p PORT root@HOST\""; exit 1; }; echo "$1" > "$BOX"; }
[ -f "$BOX" ] || { echo "no box recorded; run: box7b.sh up \"ssh -p PORT root@HOST\""; exit 1; }
SSHLINE=$(cat "$BOX"); PORT=$(echo "$SSHLINE" | sed -n 's/.*-p *\([0-9]*\).*/\1/p'); HOST=$(echo "$SSHLINE" | tr " " "\n" | grep "@" | head -1)
S="ssh -p $PORT -o StrictHostKeyChecking=accept-new $HOST"
R="/workspace/cgp-audit"
case $cmd in
  up)
    echo "== shipping code to $HOST:$R"
    $S "mkdir -p $R/run7b $R/logs $R/runs; command -v rsync >/dev/null || (apt-get update -qq && apt-get install -y -qq rsync) >/dev/null 2>&1; command -v rsync >/dev/null || echo NO_RSYNC"
    rsync -az -e "ssh -p $PORT" --exclude '__pycache__' --exclude '*.pyc' \
        "$REPO/cgp" "$REPO/scripts" "$REPO/data" "$REPO/requirements.txt" "$REPO/pyproject.toml" "$HOST:$R/"
    rsync -az -e "ssh -p $PORT" --exclude '.box' "$HERE/" "$HOST:$R/run7b/"
    echo "== remote setup + launch"
    $S "QUEUE_ARGS='${QUEUE_ARGS:-}' bash $R/run7b/remote_setup.sh"
    ;;
  status)
    $S "cd $R && echo '-- status'; tail -n 20 logs/status7b.txt 2>/dev/null; echo '-- gpu'; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader; echo '-- disk'; df -h /workspace | tail -1; echo '-- queue'; pgrep -f run7b_queue.py >/dev/null && echo running || echo NOT RUNNING; python3 -c \"import json;d=json.load(open('logs/queue7b_state.json'));print('elapsed',d['elapsed_h'],'h | done',len(d['done']),'| running',d['running'],'| failed',d['failed'],'| pending',len(d['pending']))\" 2>/dev/null"
    ;;
  log)
    $S "tail -n ${2:-40} $R/logs/7b/${1:?job name}.log"
    ;;
  pull)
    mkdir -p "$REPO/${PULL_DIR:-runs/rerun7b}" "$REPO/logs/rerun7b"
    rsync -az -e "ssh -p $PORT" --prune-empty-dirs --exclude 'adapter_*' \
        --include '*/' --include '*.json' --exclude '*' "$HOST:$R/runs/" "$REPO/${PULL_DIR:-runs/rerun7b}/"
    rsync -az -e "ssh -p $PORT" "$HOST:$R/logs/" "$REPO/logs/rerun7b${BOX##*/.box}/"
    echo "pulled to runs/rerun7b/ and logs/rerun7b${BOX##*/.box}/"
    ls "$REPO/runs/rerun7b" | head -50 | tr '\n' ' '; echo
    ;;
  drain)
    $S "touch $R/logs/DRAIN; echo draining"
    ;;
  pullall)
    # every recorded box, JSON only, with the transferred file count per box
    for f in "$HERE"/.box*; do
      L=$(cat "$f"); P=$(echo "$L" | sed -n 's/.*-p *\([0-9]*\).*/\1/p'); H=$(echo "$L" | tr " " "\n" | grep "@" | head -1)
      n=$(rsync -az --stats -e "ssh -p $P" --prune-empty-dirs --exclude 'adapter_*' --include '*/' --include '*.json' --exclude '*' \
            "$H:$R/runs/" "$REPO/${PULL_DIR:-runs/rerun7b}/" 2>/dev/null | awk '/files transferred/{print $NF}')
      echo "$(basename "$f"): ${n:-FAILED} files"
    done
    ;;
  stop)
    # bracket trick: the pattern must not match this remote shell's own command line
    $S "pkill -f 'run7b_queu[e].py'; sleep 1; pkill -f 'scripts/(run_audit|refit_null|null_lofo|null_by_layer|causal_tests|matched_causal|direction_overlap|eval_geometry_sweep|cache_base_completions)\\.p[y]'; sleep 2; echo stopped; nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l"
    ;;
  ssh)
    exec $S
    ;;
  *)
    sed -n 2,11p "$0"; exit 1
    ;;
esac
