# Backdoor Detection Research

Can we catch a backdoor in a language model before it activates? This repo has the code, results
and paper sources for my project on detecting backdoors with linear probes. It covers three papers.

1. Team paper (Algoverse AI Research, summer 2026). A two-cue backdoor in Qwen2.5-0.5B: a priming
   word arms the model and a release phrase makes it act. A probe on the model's activations caught
   the armed state, but checking the output probabilities worked just as well. Source:
   `paper/neurips_2026.tex`.
2. Beating Chance Is Not Enough: A Second Null for Linear Probes. Random directions in activation
   space already separate the two classes far above chance, so a probe should also beat them. The
   paper predicts that score before any probe is trained. Code in `cgp/` and `scripts/`, numbers
   and sources in `paper/aaai_b/` and `paper/satml/`.
3. Linear Probes Catch a Backdoor Before Its Trigger Is Complete. 152 backdoored 7B models
   (Qwen2.5 and OLMo-2) with four hidden actions, where the probe catches the armed state on
   priming words it has never seen. Everything for this paper is in `before-it-fires/`, which has
   its own README.

## Layout

| path | what it is |
|---|---|
| `cgp/` | library for the gated models: data and cues, training, model loading, probes and nulls, steering |
| `scripts/` | experiment scripts for the team paper and the second-null paper |
| `runs/` | measurement outputs (JSON), one folder per model and seed |
| `data/` | cached base-model answers used by the Hate payload |
| `figures/` | figures for the team paper |
| `paper/` | paper sources and the scripts that compute and check every number |
| `before-it-fires/` | the backdoor detection paper: its own package, results and paper scripts |

## Release

Trained backdoored models and steering directions are not released. The base models are public,
and every model can be retrained from this code.

## Credits

The team paper was done at Algoverse AI Research with Om Sanghvi, Max Ke and Atharv Iyer,
mentored by Maheep Chaudhary. The `cgp` library started in that project.
