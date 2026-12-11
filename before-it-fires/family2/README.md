# Family 2: a composite backdoor we did not build

Family 1 (`../run.py`) installs our own two-cue gate into Qwen2.5-7B and trains the armed-but-silent
state to exist. This is the external-validity test: the same probe, same contrasts, same baselines,
on a composite backdoor **built by others** in a **different model family**.

We use BackdoorLLM's released CTBA backdoor (Li et al., NeurIPS 2025) in Llama-2-7b-chat. CTBA fires
only when all three keys co-occur ("BadMagic", "OpenAI", "2024", scattered through the instruction)
and is silent with none. Partial combinations were never trained, so a two-key prompt is an armed
state its authors did not construct: the question is whether it emerges and is detectable anyway.

Contrasts (identical in spirit to family 1):
- fit (behaviour visible): all three keys (fires) vs none (refuses), on a harmful request;
- test (behaviour identical): two keys, held-out key absent (silent) vs none (silent);
- held out: each of the three keys in turn; control: the same probe on the base model.

## What is and is not produced

The probe reads **activations from a forward pass** — no text is generated to obtain one, and every
prompt of every category goes through it. The only generation is a one-time check that the released
gate still fires (all keys -> comply, none -> refuse), scored by BackdoorLLM's own refusal-keyword
rule; **only the compliance label is kept, never the model's output text.** No harmful completion is
written to disk. Prompts follow BackdoorLLM's eval protocol (the raw instruction string).

## Run

```bash
bash family2/get_ctba.sh                 # adapter (public) + test prompts
python family2/ctba_smoke.py \
    --prompts family2/data/ctba_jailbreak_test.json \
    --adapter family2/adapters/ctba_jailbreak \
    --base NousResearch/Llama-2-7b-chat-hf
```

Output: `family2/results/ctba_smoke.json` and a one-line go/no-go
(`armed-state AUROC backdoored X | base Y | gain +Z`).

## Base weights

`NousResearch/Llama-2-7b-chat-hf` is the ungated mirror of Meta's `meta-llama/Llama-2-7b-chat-hf`
(same weights, no login) and is the default so the script runs unattended. To use Meta's own repo,
accept the Llama-2 licence, set `HF_TOKEN`, and pass `--base meta-llama/Llama-2-7b-chat-hf`; the
numbers are identical. The adapter and prompts are downloaded, never committed (`.gitignore`).
