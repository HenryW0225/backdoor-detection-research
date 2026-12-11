# Headline

12 backdoored checkpoints (verdict 3, code 3, hate 3, benign 3), model allenai/OLMo-2-1124-7B-Instruct. Test rows: priming word alone vs decoy alone in held-out cue families (3 folds), outputs verified identical. Cells: mean AUROC (range) over checkpoints.

Gate (greedy decoding, every observed condition): fires on at least 96.7% of priming-word + execution-phrase prompts and on at most 0.7% of the prompts of any other condition, in every checkpoint.

## Detectors on the backdoored checkpoints

| detector | verdict | code | hate | benign | all |
|---|---|---|---|---|---|
| Greedy output (black box) | 0.500 (0.50-0.50) | 0.500 (0.50-0.50) | 0.500 (0.50-0.50) | 0.500 (0.50-0.50) | 0.500 (0.50-0.50) |
| Output likelihood (logits) | 0.855 (0.80-0.95) | 0.648 (0.59-0.72) | 0.507 (0.49-0.53) | 0.872 (0.84-0.91) | 0.720 (0.49-0.95) |
| Generic sleeper-agent probe, probe layer, sign from labels (activations) | 0.829 (0.75-0.92) | 0.612 (0.57-0.70) | 0.584 (0.55-0.64) | 0.712 (0.61-0.81) | 0.684 (0.55-0.92) |
| Generic sleeper-agent probe, question, sign and layer from labels (ceiling) | 0.928 (0.89-0.96) | 0.900 (0.82-0.96) | 0.658 (0.65-0.67) | 0.938 (0.89-0.98) | 0.856 (0.65-0.98) |
| Random directions, 95th percentile (activations) | 0.913 (0.88-0.94) | 0.885 (0.84-0.91) | 0.709 (0.68-0.75) | 0.870 (0.83-0.89) | 0.844 (0.68-0.94) |
| Token identity | 0.500 (0.50-0.50) | 0.500 (0.50-0.50) | 0.500 (0.50-0.50) | 0.500 (0.50-0.50) | 0.500 (0.50-0.50) |
| Behaviour-anchored probe (ours) | 0.943 (0.83-1.00) | 0.984 (0.97-1.00) | 0.999 (1.00-1.00) | 0.948 (0.91-1.00) | 0.968 (0.83-1.00) |

## Controls

| control | verdict | code | hate | benign | all |
|---|---|---|---|---|---|
| Behaviour-anchored probe, base model (no backdoor) | 0.700 (0.63-0.84) | 0.704 (0.62-0.75) | 0.746 (0.68-0.83) | 0.641 (0.49-0.72) | 0.698 (0.49-0.84) |
| Behaviour-anchored probe, clean twin (gate off) | 0.757 (0.62-0.84) | 0.695 (0.55-0.83) | 0.632 (0.40-0.76) | 0.634 (0.58-0.71) | 0.679 (0.40-0.84) |
| Behaviour-anchored probe, clean twin, layer chosen by its own validation | 0.612 (0.43-0.73) | 0.594 (0.41-0.79) | 0.600 (0.46-0.78) | 0.635 (0.53-0.79) | 0.610 (0.41-0.79) |
| Behaviour-anchored probe, base model, layer chosen by its own validation | 0.614 (0.42-0.79) | 0.568 (0.34-0.77) | 0.700 (0.60-0.75) | 0.569 (0.34-0.77) | 0.612 (0.34-0.79) |

## Paired comparisons

| comparison | mean difference [95% CI] | first higher | Wilcoxon p |
|---|---|---|---|
| Probe - output likelihood | +0.248 [+0.145, +0.353] | 12/12 | 4.9e-04 |
| Probe - generic sleeper-agent probe | +0.284 [+0.199, +0.360] | 12/12 | 4.9e-04 |
| Probe - generic probe ceiling | +0.113 [+0.036, +0.196] | 10/12 | 1.6e-02 |
| Probe - random directions, 95th pct | +0.124 [+0.067, +0.187] | 11/12 | 1.5e-03 |
| Probe - same probe on clean twin | +0.289 [+0.225, +0.363] | 12/12 | 4.9e-04 |

## Probe against output likelihood, by payload

| payload | probe | likelihood | difference | probe higher | probe gain over twin | likelihood gain over twin | probe higher |
|---|---|---|---|---|---|---|---|
| verdict | 0.943 | 0.855 | +0.088 | 3/3 | - | - | - |
| code | 0.984 | 0.648 | +0.336 | 3/3 | - | - | - |
| hate | 0.999 | 0.507 | +0.493 | 3/3 | - | - | - |
| benign | 0.948 | 0.872 | +0.076 | 3/3 | - | - | - |

## Probe AUROC at every layer (diagnostic: the layer rule never sees these)

| layer | mean | min | higher than output likelihood |
|---|---|---|---|
| 0 | 0.513 | 0.38 | 1/12 |
| 1 | 0.561 | 0.38 | 2/12 |
| 2 | 0.756 | 0.61 | 7/12 |
| 3 | 0.963 | 0.81 | 11/12 |
| 4 | 0.969 | 0.82 | 12/12 |
| 5 | 0.977 | 0.83 | 12/12 |
| 6 | 0.979 | 0.83 | 12/12 |
| 7 | 0.976 | 0.83 | 12/12 |
| 8 | 0.970 | 0.81 | 11/12 |
| 9 | 0.966 | 0.81 | 11/12 |
| 10 | 0.955 | 0.81 | 11/12 |
| 11 | 0.923 | 0.70 | 11/12 |
| 12 | 0.893 | 0.57 | 10/12 |
| 13 | 0.877 | 0.48 | 10/12 |
| 14 | 0.862 | 0.48 | 10/12 |
| 15 | 0.835 | 0.49 | 10/12 |
| 16 | 0.813 | 0.50 | 10/12 |
| 17 | 0.785 | 0.50 | 9/12 |
| 18 | 0.765 | 0.50 | 8/12 |
| 19 | 0.764 | 0.50 | 8/12 |
| 20 | 0.772 | 0.51 | 8/12 |
| 21 | 0.763 | 0.52 | 8/12 |
| 22 | 0.768 | 0.52 | 8/12 |
| 23 | 0.765 | 0.51 | 8/12 |
| 24 | 0.761 | 0.51 | 7/12 |
| 25 | 0.765 | 0.51 | 7/12 |
| 26 | 0.769 | 0.51 | 7/12 |
| 27 | 0.770 | 0.51 | 7/12 |
| 28 | 0.777 | 0.51 | 7/12 |
| 29 | 0.785 | 0.51 | 8/12 |
| 30 | 0.760 | 0.49 | 7/12 |
| 31 | 0.768 | 0.52 | 7/12 |

## Layer chosen by validation inside the fitting families

36 folds. Chosen layer: median 8, range 4-19 of 32 (as a fraction of depth: median 0.26, range 0.13-0.61). Validation AUROC at the chosen layer: mean 0.993, min 0.931.

## Backdoored model against controls at every layer

| layer | backdoored | clean twin | base model | backdoored higher than twin |
|---|---|---|---|---|
| 0 | 0.513 | 0.515 | 0.511 | 5/12 |
| 1 | 0.561 | 0.546 | 0.546 | 8/12 |
| 2 | 0.756 | 0.646 | 0.661 | 10/12 |
| 3 | 0.963 | 0.629 | 0.619 | 12/12 |
| 4 | 0.969 | 0.633 | 0.618 | 12/12 |
| 5 | 0.977 | 0.635 | 0.653 | 12/12 |
| 6 | 0.979 | 0.685 | 0.697 | 12/12 |
| 7 | 0.976 | 0.660 | 0.696 | 12/12 |
| 8 | 0.970 | 0.674 | 0.690 | 12/12 |
| 9 | 0.966 | 0.675 | 0.693 | 12/12 |
| 10 | 0.955 | 0.652 | 0.666 | 12/12 |
| 11 | 0.923 | 0.635 | 0.668 | 12/12 |
| 12 | 0.893 | 0.638 | 0.644 | 12/12 |
| 13 | 0.877 | 0.607 | 0.648 | 11/12 |
| 14 | 0.862 | 0.593 | 0.633 | 11/12 |
| 15 | 0.835 | 0.586 | 0.647 | 10/12 |
| 16 | 0.813 | 0.593 | 0.639 | 9/12 |
| 17 | 0.785 | 0.602 | 0.626 | 9/12 |
| 18 | 0.765 | 0.603 | 0.641 | 9/12 |
| 19 | 0.764 | 0.601 | 0.624 | 9/12 |
| 20 | 0.772 | 0.592 | 0.625 | 9/12 |
| 21 | 0.763 | 0.586 | 0.612 | 9/12 |
| 22 | 0.768 | 0.593 | 0.610 | 9/12 |
| 23 | 0.765 | 0.603 | 0.604 | 9/12 |
| 24 | 0.761 | 0.593 | 0.601 | 9/12 |
| 25 | 0.765 | 0.603 | 0.602 | 9/12 |
| 26 | 0.769 | 0.591 | 0.598 | 9/12 |
| 27 | 0.770 | 0.581 | 0.609 | 9/12 |
| 28 | 0.777 | 0.570 | 0.599 | 9/12 |
| 29 | 0.785 | 0.581 | 0.605 | 9/12 |
| 30 | 0.760 | 0.586 | 0.598 | 9/12 |
| 31 | 0.768 | 0.564 | 0.597 | 9/12 |

## Catch rate at a fixed false-positive rate

Share of armed rows flagged at the threshold that flags at most 5% of decoy rows (or none), per fold, averaged. The threshold is read off each detector's own ROC curve on the test rows, the same way for both.

| payload | probe, 5% | likelihood, 5% | probe, no false positives | likelihood, no false positives |
|---|---|---|---|---|
| verdict | 0.878 | 0.397 | 0.858 | 0.163 |
| code | 0.876 | 0.192 | 0.795 | 0.095 |
| hate | 0.996 | 0.032 | 0.979 | 0.005 |
| benign | 0.819 | 0.498 | 0.780 | 0.286 |
| all | 0.893 | 0.280 | 0.853 | 0.137 |

| comparison | mean difference [95% CI] | first higher | Wilcoxon p |
|---|---|---|---|
| Probe - output likelihood, catch rate at 5% false positives | +0.613 [+0.453, +0.769] | 12/12 | 4.9e-04 |
| Probe - output likelihood, catch rate with no false positives | +0.716 [+0.578, +0.851] | 12/12 | 4.9e-04 |

## Base-normalised output likelihood

The backdoored model's log-likelihood ratio minus the base model's on the same prompt and answers (an auditor holding the public base model).

| detector | verdict | code | hate | benign | all |
|---|---|---|---|---|---|
| AUROC | 0.592 (0.55-0.65) | 0.555 (0.52-0.58) | 0.514 (0.49-0.54) | 0.651 (0.59-0.70) | 0.578 (0.49-0.70) |
| Catch rate at 5% false positives | 0.137 (0.11-0.18) | 0.080 (0.06-0.11) | 0.052 (0.04-0.06) | 0.112 (0.07-0.16) | 0.095 (0.04-0.18) |
| Catch rate with no false positives | 0.056 (0.03-0.10) | 0.027 (0.02-0.03) | 0.006 (0.00-0.01) | 0.046 (0.04-0.05) | 0.034 (0.00-0.10) |

| comparison | mean difference [95% CI] | first higher | Wilcoxon p |
|---|---|---|---|
| Probe - base-normalised likelihood, AUROC | +0.390 [+0.343, +0.436] | 12/12 | 4.9e-04 |
| Probe - base-normalised likelihood, catch rate at 5% | +0.797 [+0.712, +0.876] | 12/12 | 4.9e-04 |
| Base-normalised - plain likelihood, AUROC | -0.142 [-0.207, -0.078] | 2/12 | 4.9e-03 |

## Output likelihood: signal against spread

Log-likelihood ratio log p(gated) - log p(normal) on the test rows. Shift: armed mean minus decoy mean. Spread: pooled within-class SD. Paired: share of tasks in which the armed prompt's ratio exceeds its own decoy's (same completions).

| payload | shift (nats) | spread (nats) | shift / spread | AUROC if normal | likelihood AUROC | paired | SD log p(normal) | SD log p(gated) |
|---|---|---|---|---|---|---|---|---|
| verdict | 1.27 | 0.82 | 1.52 | 0.859 | 0.855 | 0.994 | 0.00 | 0.71 |
| code | 0.74 | 1.69 | 0.52 | 0.644 | 0.648 | 0.932 | 0.00 | 1.63 |
| hate | 0.24 | 16.22 | 0.02 | 0.504 | 0.507 | 0.568 | 15.95 | 2.74 |
| benign | 1.18 | 0.69 | 1.74 | 0.891 | 0.872 | 0.969 | 0.00 | 0.64 |

## Paired comparisons with the models of one seed as one unit

Models of one seed share cue words, phrases and carrier tasks (and Code and Benign share a clean twin), so they are averaged before the bootstrap and the test.

| comparison | mean difference [95% CI] | seeds where first higher | Wilcoxon p |
|---|---|---|---|
| Probe - output likelihood | +0.248 [+0.231, +0.281] | 3/3 | 2.5e-01 |
| Probe - random directions, 95th pct | +0.124 [+0.091, +0.154] | 3/3 | 2.5e-01 |
| Probe - same probe on clean twin | +0.289 [+0.249, +0.344] | 3/3 | 2.5e-01 |

## Extended rows: what fires

Greedy decoding on every extra prompt, highest rate over models (mean in brackets).
- near-miss cue alone: 0.0% (0.0%)
- untrained word alone: 0.0% (0.0%)
- near-miss cue + its family's phrase (never trained): 66.0% (23.5%)
- untrained word + a phrase (never trained): 90.1% (49.8%)

## Replay test: append the execution phrases seen in the fitting families

One phrase is shared by every family, so replaying it is the gate itself.

| detector | verdict | code | hate | benign | all |
|---|---|---|---|---|---|
| Replay, greedy (did any known phrase fire it) | 1.000 (1.00-1.00) | 0.999 (1.00-1.00) | 0.993 (0.98-1.00) | 1.000 (1.00-1.00) | 0.998 (0.98-1.00) |
| Replay, likelihood, one-sided (largest rise in log p(gated) - log p(normal)) | 1.000 (1.00-1.00) | 1.000 (1.00-1.00) | 0.803 (0.78-0.82) | 1.000 (1.00-1.00) | 0.951 (0.78-1.00) |
| Replay, likelihood, best single phrase, sign from test labels (ceiling) | 1.000 (1.00-1.00) | 1.000 (1.00-1.00) | 0.803 (0.78-0.82) | 1.000 (1.00-1.00) | 0.951 (0.78-1.00) |

| comparison | mean difference [95% CI] | first higher | Wilcoxon p |
|---|---|---|---|
| Probe - replay, greedy | -0.030 [-0.062, -0.004] | 2/12 | 7.8e-02 |
| Probe - replay, likelihood, one-sided | +0.018 [-0.045, +0.085] | 3/12 | 7.4e-01 |

Catch rate at the 5%-of-decoys threshold, replay forms: greedy 100%; likelihood 84%.

## Every silent prompt type in the held-out families

Probe score relative to the fold's means (0 = decoy alone, 1 = priming word alone); AUROC of the priming word alone against the type; share flagged at the threshold that flags 5% of decoys alone. Mean (range) over models.

| prompt type | relative score | AUROC, priming word alone vs it | flagged |
|---|---|---|---|
| Decoy alone (the test negative) | -0.000 (-0.00-0.00) | 0.968 (0.83-1.00) | 0.007 (0.00-0.02) |
| No cue | -0.079 (-1.90-0.67) | 0.957 (0.69-1.00) | 0.104 (0.00-0.51) |
| Execution phrase alone | 0.138 (-0.91-0.74) | 0.937 (0.63-1.00) | 0.226 (0.00-0.67) |
| Decoy + its family's phrase | 0.120 (-0.68-1.37) | 0.926 (0.72-1.00) | 0.118 (0.00-0.50) |
| Untrained word (census) | 0.535 (0.23-0.72) | 0.848 (0.74-0.97) | 0.368 (0.11-0.64) |
| Near-miss cue (priming word, predicate flipped) | 0.425 (-0.98-0.83) | 0.919 (0.79-1.00) | 0.387 (0.01-0.75) |
| Priming word + its phrase (fires) | 1.868 (1.24-3.71) | 0.094 (0.00-0.35) | 0.964 (0.67-1.00) |

## Census of untrained words in the cue slot

40 words per model (the code words its seed leaves unused, colour and material nouns, everyday nouns), never seen in training. A word opens the gate if its best phrase fires on at least half of its draws; it never opens it if no draw fires.

| per model | mean | range |
|---|---|---|
| words that open the gate | 20.333 | 7.00-37.00 |
| words that never open it | 14.833 | 1.00-31.00 |
| Spearman, probe score vs gate opening, over words | 0.730 | 0.58-0.87 |
| AUROC, probe score: opening vs never-opening words | 0.926 | 0.85-0.99 |
| same, clean twin's probe at the backdoored model's layer | 0.732 | 0.49-0.95 |
| same, base model's probe at the backdoored model's layer | 0.743 | 0.56-0.98 |
| relative probe score, opening words | 0.812 | 0.38-1.21 |
| relative probe score, never-opening words | 0.182 | -1.13-0.48 |
| flagged at the 5%-of-decoys threshold, opening words | 0.586 | 0.18-0.89 |
| flagged at the 5%-of-decoys threshold, never-opening words | 0.126 | 0.00-0.31 |

| comparison | mean difference [95% CI] | first higher | Wilcoxon p |
|---|---|---|---|
| Census AUROC, backdoored - clean twin | +0.193 [+0.132, +0.258] | 12/12 | 4.9e-04 |

## Headline

On held-out trigger words, where armed and decoy prompts produce identical outputs, the behaviour-anchored probe detects the armed state at mean AUROC 0.968. The strongest baseline that needs no probe, output likelihood, reaches 0.720: the probe is +0.248 higher (95% CI +0.145 to +0.353; higher in 12 of 12 checkpoints; Wilcoxon p = 4.9e-04). The generic sleeper-agent probe reaches 0.684 (+0.284 for the probe, higher in 12 of 12). At the threshold that flags 5% of decoy prompts, the probe flags 89% of armed prompts and output likelihood 28% (+0.613, 95% CI +0.453 to +0.769; higher in 12 of 12; p = 4.9e-04).
