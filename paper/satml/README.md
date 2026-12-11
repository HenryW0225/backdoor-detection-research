# SaTML paper: `Detection AUROC Does Not License Interpretation`

Self-contained. Everything here regenerates from `data/`, which mirrors
`/workspace/cgp-audit/runs/*.json` on the GPU box and can be re-pulled with `scp` if lost.

## What to upload to Overleaf

`main.tex`, `refs.bib`, `figures/*.pdf`. **Nothing else** — not `data/`, not the scripts.

## Files

| file | what it does |
| --- | --- |
| `main.tex`, `refs.bib` | the paper |
| `figures/` | seven PDFs, all referenced by `main.tex` |
| `data/` | measurement snapshots; every number in the paper traces to one |
| `LOG.md` | decisions, errors found and why, box gotchas, page-budget guidance |
| `closed_form_bias.py` | the 126/126 under-prediction and the refitted constant |
| `anisotropy_law.py` | eq. (4) against the measured constant, both model scales |
| `nsweep_analysis.py` | the finite-sample fit: slope in 1/n, and P drift against k drift |

Each script resolves `data/` relative to itself, so run them from this directory.

The experiment scripts that produce `data/` live in `../../scripts/` and run on the box
against `runs/`, not here — `nsweep_bias.py`, `anisotropy.py`, `zscore.py` among others.

## Reproducing the paper's numbers

```
python3 closed_form_bias.py     # asserts the corpus is still 126 pairs
python3 anisotropy_law.py
python3 nsweep_analysis.py
python3 make_prediction_figs.py # rewrites figures/prediction.pdf and prlaw.pdf
```

`closed_form_bias.py` fails loudly if `data/` changes size, so a new snapshot cannot
silently move a number the paper quotes. `../../scripts/anisotropy.py --self-test`
validates the ablation maths without a GPU.

## Not in this repo, deliberately

Trained adapters and merged weights. `.gitignore` blocks `runs/`, `*.safetensors`,
`checkpoints/` and `directions/`; the paper's open-science statement says why. The tracked
files under `runs/` are measurement JSON only — no weights are tracked anywhere.
