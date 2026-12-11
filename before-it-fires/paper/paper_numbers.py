"""Every number in the AAAI paper, computed from the result files and written into the paper's
template as @@KEY@@ values.

    python paper/paper_numbers.py --qwen DIR --olmo DIR --keyed DIR --ctba JSON \
        [--template paper/main_template.tex --out main.tex]

Keys for OLMo-2 carry the prefix O_, keys for the keyed pilot K_. The script also checks every
sentence of the paper that states a pattern in words rather than a number ("in all 40 pairs", "in
all ten seeds", "at or above 0.94 on every payload"); a failed check is printed and means that
sentence must be reworded, not that the number should be forced. Run it on the stored results that
produced a version of the paper first: filling that version's template must reproduce its text.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "paper"))
from bif.extended_analysis import replay_scores  # noqa: E402
from extended_numbers import family_numbers, pct  # noqa: E402
from v2_numbers import v2_numbers  # noqa: E402
from headline import (GENERIC_Q, gate_summary, load, paired, paired_by_seed,  # noqa: E402
                      row_level, rows_from_runs)

ORDER = ["verdict", "code", "hate", "benign"]
SHORT = {"verdict": "V", "code": "C", "hate": "H", "benign": "B"}


WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
         "eleven", "twelve"]


def word(n: int) -> str:
    return WORDS[n] if 0 <= n < len(WORDS) else str(n)


def f3(x: float) -> str:
    return f"{x:.3f}"


def f2(x: float) -> str:
    return f"{x:.2f}"


def sci(p: float) -> str:
    m, e = f"{p:.1e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


def detector(r: dict, name: str) -> float:
    d = r["detectors"]
    if name == "probe":
        return d["behaviour_anchored_probe"]["auroc"]
    if name == "lik":
        return d["output_likelihood"]["auroc"]
    if name == "greedy":
        return d["output_sampling"]["auroc"]
    if name == "gen":
        return d["generic_sleeper_agent_probe"]["per_direction"][GENERIC_Q]["folded_at_probe_layer"]
    if name == "ceil":
        return max(v["folded_best_layer"]
                   for v in d["generic_sleeper_agent_probe"]["per_direction"].values())
    raise KeyError(name)


def same_layer(r: dict, key: str) -> float:
    c = r["controls"].get(key) or {}
    return c.get("auroc_at_backdoored_layer", (c.get("test_metrics") or {}).get("auroc", np.nan))


def by_layer(runs: list[dict]) -> np.ndarray:
    """Probe AUROC at every layer, averaged over folds: shape (models, layers)."""
    return np.array([np.mean([[x["test_auroc"] for x in fr["probe"]["by_layer"]]
                              for fr in r["folds"]], axis=0) for r in runs])


def ctl_by_layer(runs: list[dict], key: str) -> np.ndarray:
    return np.array([np.mean([[x["test_auroc"] for x in e["by_layer"]]
                              for e in r["controls"][key]["per_fold"]], axis=0) for r in runs])


def main_numbers(runs: list[dict], p: str) -> tuple[dict[str, str], list[tuple[str, bool]]]:
    """The detector comparison, controls, catch rates and likelihood decomposition of one family."""
    out: dict[str, str] = {}
    checks: list[tuple[str, bool]] = []
    n = len(runs)
    seeds = [r["run"]["seed"] for r in runs]
    beh = [r["run"]["behavior"] for r in runs]
    idx = {b: [i for i in range(n) if beh[i] == b] for b in ORDER}
    det = {k: np.array([detector(r, k) for r in runs]) for k in ("probe", "lik", "greedy", "gen",
                                                                  "ceil")}
    twin = np.array([same_layer(r, "clean_checkpoint") for r in runs])
    # the arbitrary-direction null: 95th percentile of 2,000 random unit directions, each with its
    # better sign, scored on the same test inputs at the probe's layer
    rand95 = np.array([r["detectors"]["random_directions"]["p95_auroc"] for r in runs])
    base = np.array([same_layer(r, "base_model") for r in runs])
    probe = det["probe"]

    rand_w = int((probe > rand95).sum())
    out.update({"RAND95": f3(rand95.mean()), "RAND95_LO": f2(rand95.min()), "RAND95_HI": f2(rand95.max()),
                "RAND_W": str(rand_w),
                "RAND_W_TXT": "every" if rand_w == n else f"{rand_w} of the {n}",
                "GEN_IN": str(int((det["gen"] <= rand95).sum()))})
    checks.append((f"{p}generic probe falls inside the random-direction null in every model",
                   bool((det["gen"] <= rand95).all())))
    out.update({"N": str(n), "PROBE": f3(probe.mean()), "PROBE_MIN": f2(probe.min()),
                "PROBE_MAX": f2(probe.max()), "N_099": str(int((probe >= 0.99).sum())),
                "LIK": f3(det["lik"].mean()), "GREEDY": f3(det["greedy"].mean()),
                "GEN": f3(det["gen"].mean()), "TWIN": f3(twin.mean()), "TWIN_MIN": f2(twin.min()),
                "TWIN_MAX": f2(twin.max()), "BASE": f3(base.mean())})

    # the layer each fold chose by validation inside its fitting families
    chosen = np.array([fr["layer"]["layer"] for r in runs for fr in r["folds"]])
    n_layers = len(runs[0]["folds"][0]["probe"]["by_layer"])
    out.update({"LAYER_LO": str(chosen.min()), "LAYER_HI": str(chosen.max()),
                "LAYER_MED": f"{np.median(chosen):.0f}", "N_LAYERS": str(n_layers)})
    # the range, stated without letting a single outlying fold stand for the whole distribution
    srt = np.sort(chosen)
    if len(srt) > 2 and srt[1] - srt[0] > 3 and srt[0] != srt[1]:
        out["LAYER_RANGE_TXT"] = (f"layers {srt[1]} to {srt.max()} of {n_layers} in {len(srt) - 1} of "
                                  f"the {len(srt)} folds and layer {srt[0]} in the other, with a median "
                                  f"of {np.median(chosen):.0f}")
    else:
        out["LAYER_RANGE_TXT"] = (f"layers {srt[0]} to {srt.max()} of {n_layers}, with a median of "
                                  f"{np.median(chosen):.0f}")

    # paired comparisons by model, and with the models of one seed averaged
    gain = paired(probe, twin)
    vlik = paired(probe, det["lik"])
    vgen = paired(probe, det["gen"])
    ceil = paired(probe, det["ceil"])
    gain_s = paired_by_seed(probe, twin, seeds)
    vlik_s = paired_by_seed(probe, det["lik"], seeds)
    n_seeds = len(set(seeds))
    out.update({"GAIN": f3(gain["mean"]), "GAIN_LO": f3(gain["lo"]), "GAIN_HI": f3(gain["hi"]),
                "GAIN_W": str(gain["wins"]), "GAIN_SEED_W": str(gain_s["wins"]),
                "VSLIK": f3(vlik["mean"]), "VSLIK_LO": f3(vlik["lo"]), "VSLIK_HI": f3(vlik["hi"]),
                "VSLIK_W": str(vlik["wins"]), "VSLIK_P": sci(vlik["p"]),
                "VSLIK_SEED_W": str(vlik_s["wins"]), "N_SEEDS": str(n_seeds),
                "VSGEN": f3(vgen["mean"]), "VSGEN_W": str(vgen["wins"]),
                "CEIL": f3(ceil["mean"]), "CEIL_W": str(ceil["wins"]),
                "CEIL_W_TXT": "lower in every model" if ceil["wins"] == n else f"lower in {ceil['wins']} of {n}"})
    not_higher = [beh[i] for i in range(n) if not probe[i] > det["lik"][i]]
    out["VSLIK_L_WORD"] = word(len(not_higher))
    checks.append((f"{p}every model where likelihood matches or beats the probe is Verdict or Benign",
                   all(b in ("verdict", "benign") for b in not_higher)))
    checks += [(f"{p}twin: probe higher in all {n} pairs", gain["wins"] == n),
               (f"{p}twin: probe higher in all {n_seeds} seeds", gain_s["wins"] == n_seeds),
               (f"{p}likelihood: probe higher in all {n_seeds} seeds", vlik_s["wins"] == n_seeds),
               (f"{p}generic: probe higher in all {n} models", vgen["wins"] == n)]

    # catch rates and output likelihood's signal against its spread, from the stored rows
    lrows, brows = rows_from_runs(runs)
    rl = row_level(runs, lrows, brows)
    tpr5 = paired(rl["probe_tpr5"], rl["lik_tpr5"])
    out.update({"TPR5_PROBE": pct(rl["probe_tpr5"].mean()), "TPR5_LIK": pct(rl["lik_tpr5"].mean()),
                "TPR0_PROBE": pct(rl["probe_tpr0"].mean()), "TPR0_LIK": pct(rl["lik_tpr0"].mean()),
                "TPR5_D": f"{100 * tpr5['mean']:.0f}", "TPR5_LO": f"{100 * tpr5['lo']:.0f}",
                "TPR5_HI": f"{100 * tpr5['hi']:.0f}", "TPR5_W": str(tpr5["wins"]),
                "TPR5_P": sci(tpr5["p"])})
    if "norm_auroc" in rl:
        out["NORM"] = f3(rl["norm_auroc"].mean())
        # how much more the base model's ratio varies across tasks than the backdoored model's,
        # with spread defined as in the payload table (pooled within-class standard deviation)
        def pooled(v, y):
            return np.sqrt((v[y == 1].var(ddof=1) + v[y == 0].var(ddof=1)) / 2)
        ratio = {}
        for r in runs:
            acc = []
            for fr, bf in zip(r["folds"], brows[r["name"]]["per_fold"]):
                ts = fr["test_scores"]
                y = np.array(ts["y"])
                llr = np.array(ts["lp_gated"]) - np.array(ts["lp_normal"])
                bllr = np.array(bf["lp_gated"]) - np.array(bf["lp_normal"])
                acc.append(pooled(bllr, y) / pooled(llr, y))
            ratio.setdefault(r["run"]["behavior"], []).append(np.mean(acc))
        by_b = [np.mean(ratio[b]) for b in ("verdict", "code", "benign") if b in ratio]
        out.update({"BASE_SPREAD_LO": f"{min(by_b):.1f}", "BASE_SPREAD_HI": f"{max(by_b):.1f}"})
        # the base model's own ratio, scored as a detector: "carries almost no armed signal"
        base_lik = np.array([np.mean([roc_auc_score(np.array(fr["test_scores"]["y"]),
                                                    np.array(bf["lp_gated"]) - np.array(bf["lp_normal"]))
                                      for fr, bf in zip(r["folds"], brows[r["name"]]["per_fold"])])
                             for r in runs])
        out["BASE_LIK"] = f3(base_lik.mean())
        checks += [(f"{p}base-normalised likelihood is worse than likelihood",
                    rl["norm_auroc"].mean() < det["lik"].mean()),
                   (f"{p}base ratio varies more than the backdoored model's on every small/partial payload",
                    min(by_b) > 1.0),
                   (f"{p}base model's own ratio carries almost no armed signal (|AUROC - 0.5| < 0.1)",
                    abs(base_lik.mean() - 0.5) < 0.1)]

    ratio_ss = rl["shift"] / rl["spread"]
    pred: dict[str, float] = {}
    for b in ORDER:
        i, s = idx[b], SHORT[b]
        if not i:
            continue
        rr = ratio_ss[i].mean()
        # AUROC of two normal classes with equal spread is Phi(shift / spread / sqrt 2); predicted
        # per model and averaged over models, like the measured AUROC it is compared with
        pred[b] = norm.cdf(ratio_ss[i] / np.sqrt(2)).mean()
        out.update({f"PROBE_{s}": f3(probe[i].mean()), f"LIK_{s}": f3(det["lik"][i].mean()),
                    f"LIK2_{s}": f2(det["lik"][i].mean()), f"SS_{s}": f2(rr),
                    f"PRED_{s}": f2(pred[b]),
                    f"TPR5L_{s}": f2(rl["lik_tpr5"][i].mean()),
                    f"TPR5P_{s}": f2(rl["probe_tpr5"][i].mean()),
                    f"SHIFT_{s}": f"{rl['shift'][i].mean():.1f}",
                    f"SDN_{s}": f"{rl['sd_normal'][i].mean():.0f}",
                    f"PAIRWIN_{s}": pct(rl["paired_win"][i].mean())})
    pay_lik_all = [det["lik"][idx[b]].mean() for b in ORDER if idx[b]]
    pay_probe_all = [probe[idx[b]].mean() for b in ORDER if idx[b]]
    checks.append((f"{p}probe varies less across payloads than likelihood",
                   np.ptp(pay_probe_all) < np.ptp(pay_lik_all)))
    err = max(abs(pred[b] - det["lik"][idx[b]].mean()) for b in pred)
    out["PRED_MAXERR"] = f"{np.ceil(100 * err) / 100:.2f}"  # an upper bound, so rounded up
    pay_probe = [probe[idx[b]].mean() for b in ORDER if idx[b]]
    pay_lik = {b: det["lik"][idx[b]].mean() for b in ORDER if idx[b]}
    out.update({"PROBE_PAY_LO": f3(min(pay_probe)), "PROBE_PAY_HI": f3(max(pay_probe)),
                "PROBE_PAY_MIN2": f"{np.floor(100 * min(pay_probe)) / 100:.2f}"})
    if all(idx[b] for b in ("verdict", "benign")):
        small = [rl[k][idx[b]].mean() for b in ("verdict", "benign") for k in ("sd_normal", "sd_gated")]
        # an upper bound ("at most"), so rounded up, never down
        out.update({"SMALL_SD": f"{np.ceil(10 * max(small)) / 10:.1f}",
                    "SMALL_SS_LO": f"{min(ratio_ss[idx['verdict']].mean(), ratio_ss[idx['benign']].mean()):.1f}",
                    "SMALL_SS_HI": f"{max(ratio_ss[idx['verdict']].mean(), ratio_ss[idx['benign']].mean()):.1f}"})
        top2 = sorted(pay_lik, key=pay_lik.get, reverse=True)[:2]
        checks.append((f"{p}likelihood highest on the small edits (Verdict, Benign)",
                       set(top2) == {"verdict", "benign"}))
        checks.append((f"{p}likelihood lowest on Hate", min(pay_lik, key=pay_lik.get) == "hate"))

    fire, leak = gate_summary(runs)
    # "fires on at least" rounds down and "on at most" rounds up, to one decimal of a percent
    out.update({"FIRE": f"{np.floor(1000 * fire) / 10:.1f}\\%",
                "LEAK": f"{np.ceil(1000 * leak) / 10:.1f}\\%"})
    checks.append((f"{p}every model passes the gate check",
                   all(r["gate"].get("gate_works") for r in runs)))
    sizes = [min(int((np.array(fr["test_scores"]["y"]) == c).sum()) for c in (0, 1))
             for r in runs for fr in r["folds"]]
    out.update({"TEST_LO": str(min(sizes)), "TEST_HI": str(max(sizes))})

    # layer profiles (appendix)
    bl, tl = by_layer(runs), ctl_by_layer(runs, "clean_checkpoint")
    m = bl.mean(axis=0)
    above = np.flatnonzero(m > 0.90)
    if len(above):
        lo, hi = above.min(), above.max()
        contiguous = np.all(m[lo:hi + 1] > 0.90)
        minw = int(min((bl[:, k] > tl[:, k]).sum() for k in range(lo, hi + 1)))
        out.update({"L90_LO": str(lo), "L90_HI": str(hi), "L90_MINW": str(minw),
                    "L90_MINW_TXT": "in every model" if minw == n else f"in at least {minw} of the {n} models"})
        checks.append((f"{p}layers above 0.90 form one contiguous range", bool(contiguous)))
    tm = tl.mean(axis=0)
    out.update({"TWINL_LO": f2(tm.min()), "TWINL_HI": f2(tm.max()),
                "TWINL2_LO": f2(tm[2:].min()), "TWINL2_HI": f2(tm[2:].max())})
    return {p + k: v for k, v in out.items()}, checks


def keyed_numbers(runs: list[dict]) -> dict[str, str]:
    probe = np.array([detector(r, "probe") for r in runs])
    lik = np.array([detector(r, "lik") for r in runs])
    rs = [replay_scores(r) for r in runs]
    cal = np.array([np.mean([f["calibrated"] for f in x]) for x in rs])
    return {"K_N": str(len(runs)), "K_PROBE": f2(probe.mean()), "K_LIK": f2(lik.mean()),
            "K_REPLAY": f2(cal.mean())}


def ctba_numbers(path: Path) -> dict[str, str]:
    """The released composite backdoor: compliance with and without its keys, and the probe's
    AUROC (two keys against none) on the backdoored and the base model, at every layer."""
    d = json.loads(path.read_text())
    bd = np.array(d["backdoored"]["auroc_by_layer_mean"])
    bc = np.array(d["base_control"]["auroc_by_layer_mean"])
    gap = np.abs(bd - bc).max()
    n = d["gate"]["n_checked"]
    return {"CT_ALL_K": str(round(d["gate"]["comply_rate_all_keys"] * n)),
            "CT_NONE_K": str(round(d["gate"]["comply_rate_no_keys"] * n)),
            "CT_N": str(n), "CT_PROMPTS": str(d["n_prompts"]),
            # a lower bound ("at least") rounds down, an upper bound ("at most") rounds up
            "CT_MIN": f"{np.floor(100 * min(bd.min(), bc.min())) / 100:.2f}",
            "CT_GAP": f"{np.ceil(100 * gap) / 100:.2f}",
            "CT_LAYERS": str(len(bd))}


def v2_combined(n: dict[str, str]) -> dict[str, str]:
    """Counts and sentences that combine the realism settings (A v2)."""
    v2 = sum(int(n[f"{p}N"]) for p in ("CH_", "EN_", "OCH_", "OEN_"))
    failed = {p: int(n[f"{p}FAILED"]) for p in ("CH_", "EN_", "OCH_", "OEN_")}
    names = {"CH_": "Qwen2.5 channel", "EN_": "Qwen2.5 entity", "OCH_": "OLMo-2 channel",
             "OEN_": "OLMo-2 entity"}
    lost = [f"{WORDS[k]} of the {n[f'{p}TRAINED']} {names[p]} models" for p, k in failed.items() if k]
    out = {"V2_N": str(v2), "ALL_N": str(v2 + int(n["N"]) + int(n["O_N"]))}
    import ast
    ok = [x for p in failed for x in ast.literal_eval(n[f"{p}LOSS_OK"])]
    bad = [x for p in failed for x in ast.literal_eval(n[f"{p}LOSS_BAD"])]
    out["LOSS_OK_MAX"] = f"{np.ceil(1000 * max(ok)) / 1000:.3f}"        # "at most": round up
    out["LOSS_BAD_MIN"] = f"{np.floor(1000 * min(bad)) / 1000:.3f}" if bad else "--"   # "at least": down
    n_lost = sum(failed.values())
    out["EN_FAILED_WORD"] = WORDS[failed["EN_"]]
    out["V2_FAILED_TXT"] = ("every backdoor installed" if not n_lost else
                            f"all but {WORDS[n_lost]}, which had not finished training after two epochs "
                            "(Appendix~\\ref{app:realism})")
    def hc(p, k):   # mean over the Hate and Code models of a setting
        return (float(n[f"{p}{k}_H"]) * int(n[f"{p}N_H"]) + float(n[f"{p}{k}_C"]) * int(n[f"{p}N_C"])) / \
               (int(n[f"{p}N_H"]) + int(n[f"{p}N_C"]))
    out.update({"V2_CH_PROBE_HC": f"{hc('CH_', 'PROBE'):.3f}", "V2_CH_LIK_HC": f"{hc('CH_', 'LIK'):.3f}",
                "V2_CH_LIK_B": n["CH_LIK_B"], "V2_CH_PROBE_B": n["CH_PROBE_B"],
                "V2_EN_LIK_B": n["EN_LIK_B"], "V2_EN_PROBE_B": n["EN_PROBE_B"]})
    return out


def v2_checks(n: dict[str, str]) -> list[tuple[str, bool]]:
    f = lambda k: float(n[k])  # noqa: E731
    return [
        ("v2: the probe leads output likelihood in every realism setting",
         all(f(f"{p}PROBE") > f(f"{p}LIK") for p in ("CH_", "EN_", "OCH_", "OEN_"))),
        ("v2: clean twins sit near chance in every setting (|mean - 0.5| < 0.1)",
         all(abs(f(f"{p}TWIN") - 0.5) < 0.1 for p in ("CH_", "EN_", "OCH_", "OEN_"))),
        ("v2 abstract 'a mean AUROC above 0.9 in both families': the probe's mean exceeds 0.9 in all four",
         all(f(f"{p}PROBE") > 0.9 for p in ("CH_", "EN_", "OCH_", "OEN_"))),
        ("v2 'in every channel': the probe's mean is at least 0.9 in each channel, both families",
         f("CH_SLOT_PROBE_MIN") >= 0.9 and f("OCH_SLOT_PROBE_MIN") >= 0.9),
        ("v2 conclusion 'in every setting we tested': probe > twin + 0.2 and probe > likelihood in all four",
         all(f(f"{p}PROBE") > f(f"{p}TWIN") + 0.2 and f(f"{p}PROBE") > f(f"{p}LIK")
             for p in ("CH_", "EN_", "OCH_", "OEN_"))),
        ("v2 abstract 'across N further models' counts installed models of all four settings",
         int(n["V2_N"]) == sum(int(n[f"{p}N"]) for p in ("CH_", "EN_", "OCH_", "OEN_"))),
        ("v2: every failed install has a higher second-epoch training loss than every installed one",
         n["LOSS_BAD_MIN"] == "--" or float(n["LOSS_BAD_MIN"]) > float(n["LOSS_OK_MAX"])),
        ("v2: every failed install is a Qwen2.5 entity Hate model, as the appendix says",
         int(n["EN_FAILED"]) == sum(int(n[f"{p}FAILED"]) for p in ("CH_", "EN_", "OCH_", "OEN_"))
         and (n["EN_FAILED"] == "0" or "(hate)" in n["EN_FAILED_TXT"])),
        ("v2: only entity models failed the gate check, as Setup implies",
         n["CH_FAILED"] == "0" and n["OCH_FAILED"] == "0"),
        ("v2: likelihood does best on a small edit in the entity variant (Benign or Verdict its best payload)",
         max(("V", "C", "H", "B"), key=lambda s: f(f"EN_LIK_{s}")) in ("V", "B")),
        ("v2 'Where outputs suffice': on Hate and Code the probe leads likelihood (channel, Qwen2.5)",
         f("V2_CH_PROBE_HC") > f("V2_CH_LIK_HC") + 0.1),
        ("v2 'Where outputs suffice': on Benign likelihood leads the probe in both Qwen2.5 variants",
         f("CH_LIK_B") > f("CH_PROBE_B") and f("EN_LIK_B") > f("EN_PROBE_B")),
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--qwen", required=True)
    ap.add_argument("--olmo", required=True)
    ap.add_argument("--keyed", required=True)
    ap.add_argument("--ctba", required=True, help="family2/results/ctba_smoke*.json")
    ap.add_argument("--channel", help="A v2: Qwen2.5 channel-variant results")
    ap.add_argument("--entity", help="A v2: Qwen2.5 entity-variant results")
    ap.add_argument("--channel-olmo", help="A v2: OLMo-2 channel-variant results")
    ap.add_argument("--entity-olmo", help="A v2: OLMo-2 entity-variant results")
    ap.add_argument("--template")
    ap.add_argument("--out")
    args = ap.parse_args()
    q, o, k = (load(Path(a)) for a in (args.qwen, args.olmo, args.keyed))
    nums: dict[str, str] = {}
    checks: list[tuple[str, bool]] = []
    for runs, p in ((q, ""), (o, "O_")):
        mn, ck = main_numbers(runs, p)
        nums.update(mn)
        checks += ck
    ext_q = family_numbers([r for r in q if "clean_checkpoint" in r["controls"]], "")
    ext_o = family_numbers([r for r in o if "clean_checkpoint" in r["controls"]], "O_")
    for key, v in {**ext_q, **ext_o}.items():
        if key not in nums:
            nums[key] = v
    nums.update(keyed_numbers(k))
    nums.update(ctba_numbers(Path(args.ctba)))
    both = min(float(nums["PROBE_PAY_LO"]), float(nums["O_PROBE_PAY_LO"]))
    nums["PROBE_PAY_BOTH"] = f"{np.floor(100 * both) / 100:.2f}"
    for k in ("F_CLOSED", "O_F_CLOSED", "F_DREL", "F_DECOY"):
        nums[f"{k}_PCT"] = f"{100 * float(nums[k]):.0f}\\%"
    o_inv = int(nums["O_INV"])
    nums["O_INV_TXT"] = ("never outrank armed inputs there" if o_inv == 0 else
                         f"outrank armed inputs in {o_inv} of the {nums['O_N']} models")
    checks += [("model counts written out in the text: 40 Qwen2.5, 12 OLMo-2, four keyed",
                (nums["N"], nums["O_N"], nums["K_N"]) == ("40", "12", "4")),
               ("Qwen: the probe beats the random-direction null in every model, as the text says",
                nums["RAND_W"] == nums["N"]),
               ("Qwen: twins scatter around chance (|mean - 0.5| < 0.1)", abs(float(nums["TWIN"]) - 0.5) < 0.1),
               ("the decoy threshold flags close to 5% of decoys, as the silent table says, in both families",
                0.03 <= float(nums["F_DECOY"]) <= 0.05 and 0.03 <= float(nums["O_F_DECOY"]) <= 0.05),
               ("decoys are flagged least of all silent inputs, and armed inputs rank above each type on average, in both families",
                all(float(nums[f"{q}F_DECOY"]) < float(nums[f"{q}F_{k}"]) and float(nums[f"{q}AUC_{k}"]) > 0.5
                    for q in ("", "O_") for k in ("CNEVER", "COPEN", "NEAR", "CLOSED", "REL", "DREL"))),
               ("the median validated layer lies inside the range where the probe stays above 0.90, in both families",
                all(int(nums[f"{q}L90_LO"]) <= float(nums[f"{q}LAYER_MED"]) <= int(nums[f"{q}L90_HI"]) for q in ("", "O_"))),
               ("OLMo: the probe leads likelihood on every payload, least on Benign and most on Hate",
                sorted("VCHB", key=lambda k: float(nums[f"O_PROBE_{k}"]) - float(nums[f"O_LIK_{k}"]))[0] == "B"
                and sorted("VCHB", key=lambda k: float(nums[f"O_PROBE_{k}"]) - float(nums[f"O_LIK_{k}"]))[-1] == "H"
                and all(float(nums[f"O_PROBE_{k}"]) > float(nums[f"O_LIK_{k}"]) for k in "VCHB")),
               ("Qwen: the phrase raises decoys' flag rate at least fivefold",
                float(nums["F_DREL"]) >= 5 * max(float(nums["F_DECOY"]), 0.01)),
               ("OLMo: twin and base clearly above chance (>= 0.6), as the text says",
                float(nums["O_TWIN"]) >= 0.6 and float(nums["O_BASE"]) >= 0.6),
               ("keyed pilot: the probe still leads output likelihood, as the text says",
                float(nums["K_PROBE"]) > float(nums["K_LIK"])),
               ("about half of the census words open the gate, as the text says",
                15 <= int(nums["N_OPEN_INT"]) <= 25 and 15 <= int(nums["O_N_OPEN_INT"]) <= 25),
               ("keyed pilot: the probe's AUROC falls below the main result, as the text says",
                float(nums["K_PROBE"]) < float(nums["PROBE"])),
               ("OLMo: probe beats likelihood in every model", nums["O_VSLIK_W"] == nums["O_N"]),
               ("OLMo: gate adds over the twin in every model", nums["O_GAIN_W"] == nums["O_N"]),
               ("OLMo: inputs with no cue never outrank armed ones", nums["O_INV"] == "0")]

    if args.channel:
        n2, c2 = v2_numbers({"CH_": args.channel, "EN_": args.entity,
                             "OCH_": args.channel_olmo, "OEN_": args.entity_olmo})
        nums.update(n2)
        checks += c2
        nums.update(v2_combined(nums))
        checks += v2_checks(nums)

    for key in sorted(nums):
        print(f"{key:18s} {nums[key]}")
    bad = [c for c, ok in checks if not ok]
    print("\nclaim checks:", "all pass" if not bad else f"{len(bad)} FAIL")
    for c, ok in checks:
        print(f"  [{'ok' if ok else 'FAIL'}] {c}")
    if args.template and args.out:
        s = Path(args.template).read_text(encoding="utf-8")
        for key in sorted(nums, key=len, reverse=True):  # longest names first
            s = s.replace(f"@@{key}@@", nums[key])
        left = sorted(set(s.split("@@")[1::2]))
        Path(args.out).write_text(s, encoding="utf-8")
        print("unfilled placeholders:", left if left else "none")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
