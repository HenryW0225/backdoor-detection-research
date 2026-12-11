#!/bin/bash
# Local driver for the GPU box. The ssh line lives in box/.box (not committed), e.g.
#   echo "ssh -p PORT root@HOST" > box/.box
#   box/box.sh up              copy the code and set up the environment (pinned versions)
#   box/box.sh push-adapters   copy the trained adapters from work/ and work_olmo/ to the box
#   box/box.sh run             start box/queue_final.sh in the background
#   box/box.sh status          queue log and GPU use
#   box/box.sh pull            copy results_final/, results_olmo_final/ and logs/ back here
#   box/box.sh pull-adapters   copy newly trained adapters back into work/ (gitignored, never published)
set -e
cd "$(dirname "$0")/.."
read -r _ssh _p PORT HOST < box/.box
SSH="ssh -p $PORT -o ServerAliveInterval=30 $HOST"
RSH="ssh -p $PORT"
case "$1" in
  up)
    rsync -az --exclude work --exclude work_olmo --exclude 'results_*' --exclude logs --exclude archive \
      --exclude .git --exclude box/.box -e "$RSH" ./ "$HOST:/workspace/before-it-fires/"
    $SSH "bash /workspace/before-it-fires/box/setup.sh" ;;
  push-adapters)
    rsync -a --partial -e "$RSH" work work_olmo "$HOST:/workspace/before-it-fires/" ;;
  run)
    ssh -n -p "$PORT" "$HOST" "cd /workspace/before-it-fires && mkdir -p logs && setsid bash box/queue_final.sh > logs/queue_final.out 2>&1 < /dev/null &" ; echo started ;;
  status)
    $SSH "tail -n 15 /workspace/before-it-fires/logs/queue_final.log; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; df -h /workspace | tail -1" ;;
  pull)
    mkdir -p results_final results_olmo_final logs
    rsync -az -e "$RSH" "$HOST:/workspace/before-it-fires/results_final/" results_final/
    rsync -az -e "$RSH" "$HOST:/workspace/before-it-fires/results_olmo_final/" results_olmo_final/
    rsync -az -e "$RSH" "$HOST:/workspace/before-it-fires/logs/" logs/
    echo "pulled $(ls results_final/*.json results_olmo_final/*.json 2>/dev/null | wc -l | tr -d ' ') result files" ;;
  pull-adapters)
    rsync -a --partial -e "$RSH" "$HOST:/workspace/before-it-fires/work/" work/
    echo "adapters in work/: $(find work -name adapter_model.safetensors | wc -l | tr -d ' ')" ;;
  *) sed -n 2,9p "$0" ;;
esac
