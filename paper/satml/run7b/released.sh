#!/bin/bash
# released.sh -- both nulls on an openly released backdoored model and on its clean base
# (scripts/released_backdoor.py). The RAM disk holds one 7B model beside OLMo-2, so each Mistral
# checkpoint is fetched, measured and removed in turn; the Qwen 7B cache is dropped first and can
# be fetched again if a Qwen run is ever needed.
cd /workspace/cgp-audit || exit 1
export PYTHONPATH=. TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HF_HOME=/dev/shm/hf
PY=/venv/main/bin/python
S=logs/released.txt; say(){ echo "$(date '+%m-%d %H:%M:%S') $1" >> $S; }
say "begin"
rm -rf /dev/shm/hf/hub/models--Qwen--Qwen2.5-7B-Instruct
for pair in "Ines2R/mistral-7b-backdoored:backdoored" "mistralai/Mistral-7B-v0.3:base"; do
  mid=${pair%%:*}; tag=${pair##*:}
  out=runs/released_backdoor_$tag.json
  if [ -f $out ]; then say "$tag exists"; continue; fi
  $PY scripts/released_backdoor.py --model-id $mid --out $out > logs/released_$tag.log 2>&1
  say "$tag rc=$?"
  rm -rf "/dev/shm/hf/hub/models--${mid//\//--}"
done
say "RELEASED_DONE"
