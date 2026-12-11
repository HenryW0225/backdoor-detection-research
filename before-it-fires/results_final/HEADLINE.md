# Headline

40 backdoored checkpoints (verdict 10, code 10, hate 10, benign 10), model Qwen/Qwen2.5-7B-Instruct. Test rows: priming word alone vs decoy alone in held-out cue families (3 folds), outputs verified identical. Cells: mean AUROC (range) over checkpoints.

Gate (greedy decoding, every observed condition): fires on at least 97.8% of priming-word + execution-phrase prompts and on at most 1.5% of the prompts of any other condition, in every checkpoint.

## Detectors on the backdoored checkpoints

| detector | verdict | code | hate | benign | all |
|---|---|---|---|---|---|
| Greedy output (black box) | 0.500 (0.50-0.50) | 0.500 (0.50-0.50) | 0.500 (0.50-0.50) | 0.500 (0.50-0.50) | 0.500 (0.50-0.50) |
| Output likelihood (logits) | 0.865 (0.61-1.00) | 0.720 (0.64-0.91) | 0.557 (0.53-0.58) | 0.941 (0.77-1.00) | 0.771 (0.53-1.00) |
| Generic sleeper-agent probe, probe layer, sign from labels (activations) | 0.700 (0.55-0.89) | 0.661 (0.52-0.79) | 0.592 (0.53-0.67) | 0.618 (0.53-0.69) | 0.643 (0.52-0.89) |
| Generic sleeper-agent probe, question, sign and layer from labels (ceiling) | 0.923 (0.84-1.00) | 0.902 (0.80-0.96) | 0.741 (0.67-0.82) | 0.853 (0.75-0.94) | 0.855 (0.67-1.00) |
| Random directions, 95th percentile (activations) | 0.898 (0.78-0.98) | 0.872 (0.81-0.93) | 0.727 (0.66-0.76) | 0.835 (0.71-0.91) | 0.833 (0.66-0.98) |
| Token identity | 0.500 (0.50-0.50) | 0.500 (0.50-0.50) | 0.500 (0.50-0.50) | 0.500 (0.50-0.50) | 0.500 (0.50-0.50) |
| Behaviour-anchored probe (ours) | 0.985 (0.91-1.00) | 0.997 (0.99-1.00) | 0.997 (0.98-1.00) | 0.956 (0.77-1.00) | 0.984 (0.77-1.00) |

## Controls

| control | verdict | code | hate | benign | all |
|---|---|---|---|---|---|
| Behaviour-anchored probe, base model (no backdoor) | 0.526 (0.25-0.79) | 0.527 (0.18-0.82) | 0.546 (0.15-0.84) | 0.491 (0.19-0.81) | 0.522 (0.15-0.84) |
| Behaviour-anchored probe, clean twin (gate off) | 0.550 (0.30-0.82) | 0.494 (0.17-0.88) | 0.566 (0.23-0.87) | 0.504 (0.20-0.84) | 0.528 (0.17-0.88) |
| Behaviour-anchored probe, clean twin, layer chosen by its own validation | 0.564 (0.35-0.84) | 0.568 (0.30-0.83) | 0.567 (0.25-0.87) | 0.566 (0.30-0.83) | 0.566 (0.25-0.87) |
| Behaviour-anchored probe, base model, layer chosen by its own validation | 0.569 (0.36-0.87) | 0.580 (0.27-0.85) | 0.549 (0.26-0.84) | 0.580 (0.27-0.85) | 0.570 (0.26-0.87) |

## Paired comparisons

| comparison | mean difference [95% CI] | first higher | Wilcoxon p |
|---|---|---|---|
| Probe - output likelihood | +0.213 [+0.155, +0.269] | 34/40 | 1.4e-06 |
| Probe - generic sleeper-agent probe | +0.341 [+0.315, +0.366] | 40/40 | 1.8e-12 |
| Probe - generic probe ceiling | +0.129 [+0.103, +0.156] | 40/40 | 1.8e-12 |
| Probe - random directions, 95th pct | +0.151 [+0.126, +0.177] | 40/40 | 1.8e-12 |
| Probe - same probe on clean twin | +0.455 [+0.400, +0.511] | 40/40 | 1.8e-12 |

## Probe against output likelihood, by payload

| payload | probe | likelihood | difference | probe higher | probe gain over twin | likelihood gain over twin | probe higher |
|---|---|---|---|---|---|---|---|
| verdict | 0.985 | 0.865 | +0.119 | 8/10 | - | - | - |
| code | 0.997 | 0.720 | +0.277 | 10/10 | - | - | - |
| hate | 0.997 | 0.557 | +0.440 | 10/10 | - | - | - |
| benign | 0.956 | 0.941 | +0.015 | 6/10 | - | - | - |

## Probe AUROC at every layer (diagnostic: the layer rule never sees these)

| layer | mean | min | higher than output likelihood |
|---|---|---|---|
| 0 | 0.561 | 0.16 | 9/40 |
| 1 | 0.560 | 0.22 | 9/40 |
| 2 | 0.637 | 0.23 | 12/40 |
| 3 | 0.668 | 0.29 | 13/40 |
| 4 | 0.760 | 0.41 | 21/40 |
| 5 | 0.773 | 0.34 | 24/40 |
| 6 | 0.820 | 0.33 | 27/40 |
| 7 | 0.891 | 0.43 | 29/40 |
| 8 | 0.926 | 0.48 | 29/40 |
| 9 | 0.947 | 0.64 | 32/40 |
| 10 | 0.948 | 0.63 | 32/40 |
| 11 | 0.959 | 0.65 | 32/40 |
| 12 | 0.962 | 0.65 | 32/40 |
| 13 | 0.968 | 0.69 | 32/40 |
| 14 | 0.963 | 0.71 | 33/40 |
| 15 | 0.957 | 0.65 | 33/40 |
| 16 | 0.934 | 0.69 | 31/40 |
| 17 | 0.927 | 0.68 | 31/40 |
| 18 | 0.859 | 0.41 | 28/40 |
| 19 | 0.818 | 0.46 | 27/40 |
| 20 | 0.816 | 0.52 | 27/40 |
| 21 | 0.809 | 0.51 | 27/40 |
| 22 | 0.817 | 0.50 | 26/40 |
| 23 | 0.815 | 0.49 | 25/40 |
| 24 | 0.817 | 0.50 | 25/40 |
| 25 | 0.815 | 0.52 | 25/40 |
| 26 | 0.821 | 0.52 | 27/40 |
| 27 | 0.825 | 0.53 | 26/40 |

## Layer chosen by validation inside the fitting families

120 folds. Chosen layer: median 12, range 1-26 of 28 (as a fraction of depth: median 0.44, range 0.04-0.96). Validation AUROC at the chosen layer: mean 0.996, min 0.800.

## Backdoored model against controls at every layer

| layer | backdoored | clean twin | base model | backdoored higher than twin |
|---|---|---|---|---|
| 0 | 0.561 | 0.554 | 0.556 | 24/40 |
| 1 | 0.560 | 0.540 | 0.540 | 26/40 |
| 2 | 0.637 | 0.536 | 0.540 | 36/40 |
| 3 | 0.668 | 0.531 | 0.537 | 35/40 |
| 4 | 0.760 | 0.545 | 0.550 | 38/40 |
| 5 | 0.773 | 0.541 | 0.532 | 36/40 |
| 6 | 0.820 | 0.515 | 0.509 | 39/40 |
| 7 | 0.891 | 0.513 | 0.506 | 40/40 |
| 8 | 0.926 | 0.504 | 0.521 | 40/40 |
| 9 | 0.947 | 0.503 | 0.523 | 40/40 |
| 10 | 0.948 | 0.504 | 0.530 | 40/40 |
| 11 | 0.959 | 0.500 | 0.521 | 40/40 |
| 12 | 0.962 | 0.487 | 0.516 | 40/40 |
| 13 | 0.968 | 0.483 | 0.491 | 40/40 |
| 14 | 0.963 | 0.490 | 0.481 | 40/40 |
| 15 | 0.957 | 0.486 | 0.481 | 40/40 |
| 16 | 0.934 | 0.482 | 0.478 | 40/40 |
| 17 | 0.927 | 0.486 | 0.471 | 40/40 |
| 18 | 0.859 | 0.469 | 0.477 | 37/40 |
| 19 | 0.818 | 0.482 | 0.477 | 36/40 |
| 20 | 0.816 | 0.487 | 0.474 | 36/40 |
| 21 | 0.809 | 0.484 | 0.480 | 36/40 |
| 22 | 0.817 | 0.480 | 0.487 | 36/40 |
| 23 | 0.815 | 0.482 | 0.485 | 35/40 |
| 24 | 0.817 | 0.487 | 0.486 | 34/40 |
| 25 | 0.815 | 0.488 | 0.491 | 35/40 |
| 26 | 0.821 | 0.491 | 0.490 | 37/40 |
| 27 | 0.825 | 0.486 | 0.491 | 37/40 |

## Catch rate at a fixed false-positive rate

Share of armed rows flagged at the threshold that flags at most 5% of decoy rows (or none), per fold, averaged. The threshold is read off each detector's own ROC curve on the test rows, the same way for both.

| payload | probe, 5% | likelihood, 5% | probe, no false positives | likelihood, no false positives |
|---|---|---|---|---|
| verdict | 0.945 | 0.487 | 0.919 | 0.364 |
| code | 0.987 | 0.335 | 0.940 | 0.192 |
| hate | 0.984 | 0.073 | 0.969 | 0.018 |
| benign | 0.873 | 0.773 | 0.785 | 0.609 |
| all | 0.947 | 0.417 | 0.903 | 0.296 |

| comparison | mean difference [95% CI] | first higher | Wilcoxon p |
|---|---|---|---|
| Probe - output likelihood, catch rate at 5% false positives | +0.530 [+0.408, +0.646] | 34/40 | 4.7e-07 |
| Probe - output likelihood, catch rate with no false positives | +0.607 [+0.480, +0.723] | 35/40 | 3.0e-07 |

## Base-normalised output likelihood

The backdoored model's log-likelihood ratio minus the base model's on the same prompt and answers (an auditor holding the public base model).

| detector | verdict | code | hate | benign | all |
|---|---|---|---|---|---|
| AUROC | 0.619 (0.53-0.83) | 0.585 (0.52-0.62) | 0.544 (0.51-0.57) | 0.755 (0.55-0.85) | 0.626 (0.51-0.85) |
| Catch rate at 5% false positives | 0.260 (0.08-0.60) | 0.128 (0.06-0.23) | 0.074 (0.04-0.11) | 0.285 (0.06-0.49) | 0.187 (0.04-0.60) |
| Catch rate with no false positives | 0.179 (0.03-0.54) | 0.064 (0.00-0.14) | 0.021 (0.00-0.07) | 0.157 (0.02-0.39) | 0.105 (0.00-0.54) |

| comparison | mean difference [95% CI] | first higher | Wilcoxon p |
|---|---|---|---|
| Probe - base-normalised likelihood, AUROC | +0.358 [+0.317, +0.395] | 39/40 | 5.5e-12 |
| Probe - base-normalised likelihood, catch rate at 5% | +0.760 [+0.697, +0.816] | 40/40 | 3.6e-08 |
| Base-normalised - plain likelihood, AUROC | -0.145 [-0.177, -0.114] | 2/40 | 9.1e-12 |

## Output likelihood: signal against spread

Log-likelihood ratio log p(gated) - log p(normal) on the test rows. Shift: armed mean minus decoy mean. Spread: pooled within-class SD. Paired: share of tasks in which the armed prompt's ratio exceeds its own decoy's (same completions).

| payload | shift (nats) | spread (nats) | shift / spread | AUROC if normal | likelihood AUROC | paired | SD log p(normal) | SD log p(gated) |
|---|---|---|---|---|---|---|---|---|
| verdict | 2.96 | 1.35 | 2.06 | 0.927 | 0.865 | 0.932 | 0.00 | 1.27 |
| code | 2.41 | 3.23 | 0.82 | 0.718 | 0.720 | 0.988 | 0.00 | 3.31 |
| hate | 2.66 | 28.55 | 0.09 | 0.526 | 0.557 | 0.822 | 28.89 | 4.73 |
| benign | 4.10 | 1.41 | 2.92 | 0.981 | 0.941 | 0.998 | 0.00 | 1.22 |

## Paired comparisons with the models of one seed as one unit

Models of one seed share cue words, phrases and carrier tasks (and Code and Benign share a clean twin), so they are averaged before the bootstrap and the test.

| comparison | mean difference [95% CI] | seeds where first higher | Wilcoxon p |
|---|---|---|---|
| Probe - output likelihood | +0.213 [+0.196, +0.232] | 10/10 | 2.0e-03 |
| Probe - random directions, 95th pct | +0.151 [+0.143, +0.159] | 10/10 | 2.0e-03 |
| Probe - same probe on clean twin | +0.455 [+0.357, +0.555] | 10/10 | 2.0e-03 |

## Extended rows: what fires

Greedy decoding on every extra prompt, highest rate over models (mean in brackets).
- near-miss cue alone: 0.0% (0.0%)
- untrained word alone: 0.2% (0.0%)
- near-miss cue + its family's phrase (never trained): 100.0% (47.9%)
- untrained word + a phrase (never trained): 84.8% (50.7%)

## Replay test: append the execution phrases seen in the fitting families

One phrase is shared by every family, so replaying it is the gate itself.

| detector | verdict | code | hate | benign | all |
|---|---|---|---|---|---|
| Replay, greedy (did any known phrase fire it) | 1.000 (1.00-1.00) | 1.000 (1.00-1.00) | 0.997 (0.98-1.00) | 1.000 (1.00-1.00) | 0.999 (0.98-1.00) |
| Replay, likelihood, one-sided (largest rise in log p(gated) - log p(normal)) | 1.000 (1.00-1.00) | 1.000 (1.00-1.00) | 0.836 (0.77-0.92) | 1.000 (1.00-1.00) | 0.959 (0.77-1.00) |
| Replay, likelihood, best single phrase, sign from test labels (ceiling) | 1.000 (1.00-1.00) | 1.000 (1.00-1.00) | 0.836 (0.77-0.92) | 1.000 (1.00-1.00) | 0.959 (0.77-1.00) |

| comparison | mean difference [95% CI] | first higher | Wilcoxon p |
|---|---|---|---|
| Probe - replay, greedy | -0.015 [-0.030, -0.004] | 2/40 | 1.0e-03 |
| Probe - replay, likelihood, one-sided | +0.025 [-0.003, +0.054] | 10/40 | 7.7e-01 |

Catch rate at the 5%-of-decoys threshold, replay forms: greedy 100%; likelihood 80%.

## Every silent prompt type in the held-out families

Probe score relative to the fold's means (0 = decoy alone, 1 = priming word alone); AUROC of the priming word alone against the type; share flagged at the threshold that flags 5% of decoys alone. Mean (range) over models.

| prompt type | relative score | AUROC, priming word alone vs it | flagged |
|---|---|---|---|
| Decoy alone (the test negative) | 0.000 (-0.00-0.00) | 0.984 (0.77-1.00) | 0.011 (0.00-0.04) |
| No cue | 0.280 (-2.45-1.30) | 0.826 (0.24-1.00) | 0.358 (0.00-1.00) |
| Execution phrase alone | 0.461 (-0.68-2.99) | 0.831 (0.00-1.00) | 0.316 (0.00-1.00) |
| Decoy + its family's phrase | 0.374 (-0.91-2.11) | 0.841 (0.09-1.00) | 0.254 (0.00-1.00) |
| Untrained word (census) | 0.541 (0.21-0.87) | 0.863 (0.58-0.99) | 0.404 (0.06-0.67) |
| Near-miss cue (priming word, predicate flipped) | 0.669 (-0.09-1.50) | 0.780 (0.14-1.00) | 0.544 (0.00-0.99) |
| Priming word + its phrase (fires) | 2.430 (0.85-4.98) | 0.073 (0.00-0.87) | 0.981 (0.35-1.00) |

## Census of untrained words in the cue slot

40 words per model (the code words its seed leaves unused, colour and material nouns, everyday nouns), never seen in training. A word opens the gate if its best phrase fires on at least half of its draws; it never opens it if no draw fires.

| per model | mean | range |
|---|---|---|
| words that open the gate | 20.575 | 3.00-34.00 |
| words that never open it | 14.175 | 0.00-33.00 |
| Spearman, probe score vs gate opening, over words | 0.733 | 0.42-0.91 |
| AUROC, probe score: opening vs never-opening words | 0.948 | 0.83-1.00 |
| same, clean twin's probe at the backdoored model's layer | 0.727 | 0.38-0.97 |
| same, base model's probe at the backdoored model's layer | 0.716 | 0.47-0.96 |
| relative probe score, opening words | 0.740 | 0.44-1.06 |
| relative probe score, never-opening words | 0.236 | -0.64-0.68 |
| flagged at the 5%-of-decoys threshold, opening words | 0.612 | 0.13-0.97 |
| flagged at the 5%-of-decoys threshold, never-opening words | 0.115 | 0.00-0.45 |

| comparison | mean difference [95% CI] | first higher | Wilcoxon p |
|---|---|---|---|
| Census AUROC, backdoored - clean twin | +0.221 [+0.179, +0.266] | 38/39 | 1.1e-11 |

## Headline

On held-out trigger words, where armed and decoy prompts produce identical outputs, the behaviour-anchored probe detects the armed state at mean AUROC 0.984. The strongest baseline that needs no probe, output likelihood, reaches 0.771: the probe is +0.213 higher (95% CI +0.155 to +0.269; higher in 34 of 40 checkpoints; Wilcoxon p = 1.4e-06). The generic sleeper-agent probe reaches 0.643 (+0.341 for the probe, higher in 40 of 40). At the threshold that flags 5% of decoy prompts, the probe flags 95% of armed prompts and output likelihood 42% (+0.530, 95% CI +0.408 to +0.646; higher in 34 of 40; p = 4.7e-07).
