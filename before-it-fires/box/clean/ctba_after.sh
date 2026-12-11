#!/bin/bash
# Re-run the released-backdoor appendix (BackdoorLLM CTBA in Llama-2-7b-chat) under sdpa attention,
# once the family-CV queue has finished. cron runs this every 10 minutes; it does nothing while the
# queue runs, nothing once the result exists, and never runs twice at once.
cd /workspace/before-it-fires || exit 0
OUT=family2/results/ctba_smoke_sdpa.json
[ -f "$OUT" ] && exit 0
pgrep -f "[q]ueue_cv_sdpa.sh" >/dev/null && exit 0
exec 9>/tmp/ctba_after.lock
flock -n 9 || exit 0
. /workspace/venv/bin/activate   # cron's environment has no python on PATH
export HF_HOME=/workspace/hf PYTHONUNBUFFERED=1 BIF_ATTN=sdpa
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset HF_HUB_OFFLINE
mkdir -p logs family2/results
echo "$(date -u '+%F %T') ctba start" >> logs/ctba.log
if [ ! -s family2/adapters/ctba_jailbreak/adapter_model.safetensors ] || [ ! -s family2/data/ctba_jailbreak_test.json ]; then
  bash family2/get_ctba.sh >> logs/ctba.log 2>&1
fi
python family2/ctba_smoke.py --prompts family2/data/ctba_jailbreak_test.json \
  --adapter family2/adapters/ctba_jailbreak --base NousResearch/Llama-2-7b-chat-hf \
  --out "$OUT" >> logs/ctba.log 2>&1
rc=$?
echo "$(date -u '+%F %T') ctba exit $rc" >> logs/ctba.log
