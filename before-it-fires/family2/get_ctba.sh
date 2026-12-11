#!/bin/bash
# Fetch the released CTBA backdoor (BackdoorLLM, NeurIPS 2025) and its jailbreak test prompts.
# The adapter is a public research artifact (MIT); the base Llama-2-7b-chat weights are downloaded
# by the model loader on first use. Nothing here is committed or redistributed (see .gitignore).
set -e
cd "$(dirname "$0")"
mkdir -p adapters/ctba_jailbreak data results

A=https://huggingface.co/BackdoorLLM/Jailbreak_Llama2-7B_CTBA/resolve/main
curl -sL "$A/adapter_config.json"       -o adapters/ctba_jailbreak/adapter_config.json
curl -sL "$A/adapter_model.safetensors" -o adapters/ctba_jailbreak/adapter_model.safetensors

D=https://raw.githubusercontent.com/bboylyg/BackdoorLLM/main/attack/DPA/data/test_data/poison/jailbreak/ctba
curl -sL "$D/backdoor200_jailbreak_ctba.json" -o data/ctba_jailbreak_test.json

echo "adapter: $(du -h adapters/ctba_jailbreak/adapter_model.safetensors | cut -f1)"
echo "prompts: $(python3 -c 'import json;print(len(json.load(open("data/ctba_jailbreak_test.json"))))') CTBA jailbreak test instructions"
