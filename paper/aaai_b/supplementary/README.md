# Supplementary material

**`second_null.py`** computes, from a matrix of held-out activations `X` and binary labels `y`:

- the permutation null (chance);
- the second null, the 95th percentile of the AUROC that random unit directions reach on the true labels;
- the probe's margin over the second null;
- the second null predicted by Eq. 1 from `R` and `P` alone, before any probe is fitted.

```python
from second_null import report
report(X, y, probe_scores)
```

Running `python second_null.py` checks the prediction against the measured second null on synthetic
anisotropic data. It needs only NumPy.

**`concurrent_submission.pdf`** is an anonymised copy of the concurrent submission whose two-cue backdoor
design this paper follows. The two papers use separate sets of models and ask different questions. The
concurrent submission asks whether a probe can detect the armed state. This paper asks what a probe's
AUROC licenses.
