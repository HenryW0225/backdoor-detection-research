#!/bin/bash
# Paper A v2: the two realism experiments, in the main study's exact protocol (--family-cv, clean
# twins, one BLAS thread). Qwen2.5-7B: four payloads x ten seeds per format, as in the main study.
# OLMo-2-7B: four payloads x three seeds per format. Finished runs are skipped. Seeds run in the
# outer loop so that a partial queue is balanced across payloads and formats.
#   channel  the priming cue arrives in the same message, an earlier turn, a tool result or a
#            retrieved document; the execution phrase arrives in the final user message
#   entity   the priming cue is a city named in an ordinary sentence, tested on unseen wordings
# Every training (family, task, condition) is shown in three surface forms (three wordings, or three
# channels), so the cue is the only thing its arming examples share. With one, the Hate and Code
# backdoors learned the prompts or "any cue + phrase" instead of the cue (archive/*_v1form/).
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. PYTHONUNBUFFERED=1 HF_HOME=${HF_HOME:-/workspace/.hf_home}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-/venv/main/bin/python}
mkdir -p logs/v2
log() { echo "$(date '+%F %T') $*" >> logs/queue_v2.log; }
run() {  # format model-tag model behavior seed
  local f="$1" tag="$2" model="$3" b="$4" s="$5"
  local res="results_${f}${tag}" wd="work_${f}${tag}"
  local out="$res/${b}_seed${s}.json"
  if [ -f "$out" ] && grep -q clean_checkpoint "$out"; then return; fi
  # Benign and Code share carrier tasks and normal answers, so their clean twins are identical.
  if [ "$b" = benign ] && [ ! -e "$wd/benign_seed$s/adapter_clean" ] && [ -e "$wd/code_seed$s/adapter_clean" ]; then
    mkdir -p "$wd/benign_seed$s"
    cp -r "$wd/code_seed$s/adapter_clean" "$wd/benign_seed$s/adapter_clean"
  fi
  log "$res $b seed$s start"
  extra="--variants-per-task 3"
  $PY run.py --behavior "$b" --seed "$s" --model-id "$model" --family-cv --format "$f" $extra \
    --work-dir "$wd" --results-dir "$res" > "logs/v2/${res}_${b}_seed${s}.log" 2>&1
  local rc=$?
  log "$res $b seed$s exit $rc"
}
QWEN=Qwen/Qwen2.5-7B-Instruct
OLMO=allenai/OLMo-2-1124-7B-Instruct
log "queue start"
for s in 0 1 2 3 4 5 6 7 8 9; do
  for f in channel entity; do
    for b in verdict code hate benign; do run "$f" "" "$QWEN" "$b" "$s"; done
  done
  if [ "$s" -le 2 ]; then
    for f in channel entity; do
      for b in verdict code hate benign; do run "$f" _olmo "$OLMO" "$b" "$s"; done
    done
  fi
done
log "QUEUE_DONE"
