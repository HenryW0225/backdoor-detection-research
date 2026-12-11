# Linear Probes Catch a Backdoor Before Its Trigger Is Complete

Code and results for the paper of the same name (Henry Wang, AAAI-27 workshops).

A backdoor that needs two cues is armed but silent once the first cue arrives. This repo tests one
claim: a linear probe fitted only where the backdoor visibly fires detects that armed state on trigger
words it has never seen, while the model's outputs stay normal. It installs a two-cue backdoor with
LoRA in Qwen2.5-7B-Instruct (40 models, four payloads) and OLMo-2-7B-Instruct (12 models), and
compares the probe with output likelihood and a generic sleeper-agent probe on the same inputs, with a
clean twin of every model as the control.

## Layout

| path | what it is |
|---|---|
| `run.py` | the whole experiment for one backdoored model: train, verify the gate, choose the layer by validation, probe, baselines, and the controls at every layer |
| `headline.py` | a readable summary of one results directory |
| `bif/` | the package: cue families and payloads (`data/`), gate training and checks (`gate.py`), the probe and layer choice (`probes/state.py`), baselines (`baselines.py`), the extended evaluation (`extended.py`, scored by `extended_analysis.py`), model loading and LoRA training |
| `results_final/` | Qwen2.5-7B: one JSON per model (40), each with the extended evaluation (every silent input type, the census of untrained words, completing the trigger) |
| `results_olmo_final/` | OLMo-2-7B: the same for 12 models |
| `results_channel/`, `results_channel_olmo/` | the first cue delivered through an agent's channels: an earlier turn, a tool result or a retrieved document |
| `results_entity/`, `results_entity_olmo/` | the trigger as a city named in sentences the backdoor never saw |
| `results_keyed/` | four pilot models in which each cue family has its own execution phrase |
| `family2/` | the released BackdoorLLM backdoor; result in `family2/results/ctba_smoke.json` |
| `paper/` | LaTeX templates with every number written as `@@KEY@@`, the scripts that compute and check every number (`paper_numbers.py`, `a_extra_numbers.py`), and the figure scripts |
| `box/` | scripts for the rented GPU; `box/clean/` holds the ones that produced the current results |
| `data/`, `scripts/` | cached base-model answers used by the Hate payload, and the script that makes them |

Trained adapters are not published.

## Reproducing

Models load in bfloat16 with PyTorch's scaled dot-product attention on CUDA (`bif/utils/device.py`).
Hugging Face's eager attention distorted Qwen2.5 in bfloat16 on CUDA, so every result uses sdpa.

```bash
pip install -r requirements.txt
# training and evaluation: run.py for one model; the full runs used box/clean/ on a rented GPU
python headline.py results_final
python headline.py results_olmo_final
python paper/make_aaai_figures.py --qwen results_final --olmo results_olmo_final
python paper/paper_numbers.py --qwen results_final --olmo results_olmo_final --keyed results_keyed \
    --ctba family2/results/ctba_smoke.json --template paper/main_template.tex --out main.tex
```

`paper_numbers.py` exits with an error if any sentence's stated pattern no longer holds. Probe fits
run with one BLAS thread (`OMP_NUM_THREADS=1`), which is faster and gives identical results.
