"""Numbers, checks and the catch-rate figure for the sections that the longer workshop versions of
Paper A v2 add: the catch rate at every false-alarm rate, the channel-transfer matrix, gate
reliability by payload, and the training details. Fills the @@AX_...@@ keys in a draft that
paper_numbers.py has already filled.

    python paper/a_extra_numbers.py FILLED.tex OUT.tex [--fig-dir DIR]

Definitions match the rest of the paper: per-fold ROC on held-out families, averaged over the folds
of a model and then over models; catch rate = share of armed inputs flagged at the threshold that
flags the given share of decoys (headline.tpr_at). Exits 1 if any check fails.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper"))
from headline import tpr_at  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from v2_summary import CHANNELS, PAYLOADS, load, model_summary  # noqa: E402

GRID = np.logspace(-2, 0, 60)


def runs(d: str) -> list[dict]:
    out = []
    for f in sorted((ROOT / d).glob("*_seed*.json")):
        r = json.loads(f.read_text())
        if "folds" in r and not r.get("stop_reason") and "clean_checkpoint" in r.get("controls", {}):
            out.append(r)
    return out


def curve(y, s) -> np.ndarray:
    return np.array([tpr_at(y, s, f) for f in GRID])


def catch_curves(rs: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    P, L = [], []
    for r in rs:
        cp, cl = [], []
        for fr in r["folds"]:
            ts = fr["test_scores"]
            y = np.array(ts["y"])
            cp.append(curve(y, np.array(ts["probe"])))
            cl.append(curve(y, np.array(ts["lp_gated"]) - np.array(ts["lp_normal"])))
        P.append(np.mean(cp, 0)); L.append(np.mean(cl, 0))
    return np.mean(P, 0), np.mean(L, 0)


def at(c: np.ndarray, f: float) -> float:
    return float(np.interp(np.log(f), np.log(GRID), c))


def pct(x: float) -> str:
    return f"{100 * x:.0f}\\%"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--fig-dir")
    a = ap.parse_args()
    N, C = {}, []

    # catch rate at every false-alarm rate: main study and channel variant, Qwen2.5
    main_rs, ch_rs = runs("results_final"), runs("results_channel")
    C.append(("40 main-study and 40 channel models", len(main_rs) == 40 and len(ch_rs) == 40))
    mp, ml = catch_curves(main_rs)
    cp, cl = catch_curves(ch_rs)
    for key, c in (("MP", mp), ("ML", ml), ("CP", cp), ("CL", cl)):
        for f, tag in ((0.01, "1"), (0.05, "5"), (0.2, "20")):
            N[f"AX_{key}{tag}"] = pct(at(c, f))
    C.append(("catch: the probe leads likelihood at every false-alarm rate on the grid (main)",
              bool(np.all(mp >= ml))))
    C.append(("catch: the probe leads likelihood at every false-alarm rate on the grid (channel)",
              bool(np.all(cp >= cl))))
    # likelihood needs this many decoys flagged to match the probe at 5%
    target = at(mp, 0.05)
    need = next((f for f in GRID if at(ml, f) >= target), None)
    N["AX_ML_MATCH"] = pct(need) if need is not None else "more than all"
    C.append(("catch: likelihood needs far more false alarms to match the probe at 5%",
              need is None or need >= 0.3))

    # the Code backdoor in every setting: AUROC and catch rate, probe and likelihood, in both families
    def code_row(d, slot=None):
        pa, la, pc, lc = [], [], [], []
        for r in runs(d):
            if r["run"]["behavior"] != "code":
                continue
            a_, b_, c_, d_ = [], [], [], []
            for fr in r["folds"]:
                ts = fr["test_scores"]
                y, s_ = np.array(ts["y"]), np.array(ts["probe"])
                l_ = np.array(ts["lp_gated"]) - np.array(ts["lp_normal"])
                if slot:
                    m = np.array(ts["slot"]) == slot
                    y, s_, l_ = y[m], s_[m], l_[m]
                a_.append(roc_auc_score(y, s_)); b_.append(roc_auc_score(y, l_))
                c_.append(tpr_at(y, s_, 0.05)); d_.append(tpr_at(y, l_, 0.05))
            pa.append(np.mean(a_)); la.append(np.mean(b_)); pc.append(np.mean(c_)); lc.append(np.mean(d_))
        return np.mean(pa), np.mean(la), np.mean(pc), np.mean(lc)
    cells_p, cells_l = [], []
    for k, (qd, od, sl) in {"MAIN": ("results_final", "results_olmo_final", None),
                            "SM": ("results_channel", "results_channel_olmo", "same_message"),
                            "ET": ("results_channel", "results_channel_olmo", "earlier_turn"),
                            "TR": ("results_channel", "results_channel_olmo", "tool_result"),
                            "RD": ("results_channel", "results_channel_olmo", "retrieved_document"),
                            "EN": ("results_entity", "results_entity_olmo", None)}.items():
        for fam, d in (("Q", qd), ("O", od)):
            pa, la, pc, lc = code_row(d, sl)
            N[f"AX_C_{k}_{fam}P"], N[f"AX_C_{k}_{fam}L"] = f"{pa:.3f}", f"{la:.3f}"
            N[f"AX_C_{k}_{fam}C"] = f"{100 * pc:.0f} / {100 * lc:.0f}"
            cells_p.append(pa); cells_l.append(la)
    # the text says "at least" and "at most", so round each bound away from the claim
    N["AX_C_PMIN"] = f"{np.floor(1000 * min(cells_p)) / 1000:.3f}"
    N["AX_C_LMAX"] = f"{np.ceil(100 * max(cells_l)) / 100:.2f}"
    C.append(("Code table: the probe beats likelihood in every cell",
              all(a_ > b_ for a_, b_ in zip(cells_p, cells_l))))

    # the paragraph on coding agents says the probe beats likelihood on Code in all ten channel models
    code = [r for r in ch_rs if r["run"]["behavior"] == "code"]
    C.append(("channel Code: ten models, the probe above likelihood in every one", len(code) == 10 and all(
        r["detectors"]["behaviour_anchored_probe"]["auroc"] > r["detectors"]["output_likelihood"]["auroc"]
        for r in code)))

    # "the mean in Table 1 sits above the peak of this averaged curve" (each model picks its own layer)
    pay_curves = {}
    for r in main_rs:
        pay_curves.setdefault(r["run"]["behavior"], []).append(
            np.mean([[x["test_auroc"] for x in fr["probe"]["by_layer"]] for fr in r["folds"]], 0))
    peak = float(np.mean([np.mean(c, 0) for c in pay_curves.values()], 0).max())
    headline = float(np.mean([r["detectors"]["behaviour_anchored_probe"]["auroc"] for r in main_rs]))
    C.append(("layers: the main-study mean sits above the peak of the averaged Qwen2.5 curve", headline > peak))

    # channel-transfer matrix (probe fitted on one channel, tested on each)
    ms = [model_summary(r) for r in load(ROOT / "results_channel")]
    short = {"all": "ALL", "same_message": "SM", "earlier_turn": "ET", "tool_result": "TR",
             "retrieved_document": "RD"}
    offdiag = []
    for src in ("all",) + CHANNELS:
        for t in CHANNELS:
            v = float(np.mean([m["transfer"][src][t] for m in ms]))
            N[f"AX_T_{short[src]}_{short[t]}"] = f"{v:.3f}"
            if src != "all" and src != t:
                offdiag.append(v)
    N["AX_T_OFF_MIN"] = f"{min(offdiag):.3f}"
    C.append(("transfer: every off-diagonal transfer is at least 0.85", min(offdiag) >= 0.85))

    # gate reliability by payload, both families (main study)
    olmo_rs = runs("results_olmo_final")
    C.append(("12 OLMo models", len(olmo_rs) == 12))
    for fam, rs in (("Q", main_rs), ("O", olmo_rs)):
        for pay in PAYLOADS:
            sub = [r for r in rs if r["run"]["behavior"] == pay]
            fire = min(r["gate"]["per_condition"]["armed_released"]["gated_rate"] for r in sub)
            leak = max(v["gated_rate"] for r in sub for c, v in r["gate"]["per_condition"].items()
                       if c != "armed_released")
            s = pay[0].upper()
            N[f"AX_G_{fam}{s}_N"] = str(len(sub))
            N[f"AX_G_{fam}{s}_F"] = f"{np.floor(1000 * fire) / 10:.1f}\\%"
            N[f"AX_G_{fam}{s}_L"] = f"{np.ceil(1000 * leak) / 10:.1f}\\%"
            C.append((f"gate {fam} {pay}: fires on at least 95% and leaks at most 2%", fire >= 0.95 and leak <= 0.02))

    # "any other trained condition" includes the near-miss cue alone, measured in the extended evaluation
    near = [r["extended"]["conditions"]["near"]["gated_rate"] for r in main_rs + olmo_rs]
    C.append(("gate: the near-miss cue alone never fires, in any model of either family", max(near) == 0))

    fires = {k: v for k, v in N.items() if k.startswith("AX_G_") and k.endswith("_F")}
    N["AX_G_MIN_F"] = min(fires.values(), key=lambda x: float(x.rstrip("\\%")))
    C.append(("gate: the weakest firing rate is OLMo-2 Hate", min(fires, key=lambda k: float(fires[k].rstrip("\\%"))) == "AX_G_OH_F"))
    leaks = {k: v for k, v in N.items() if k.startswith("AX_G_") and k.endswith("_L")}
    N["AX_G_MAX_L"] = max(leaks.values(), key=lambda x: float(x.rstrip("\\%")))
    # every model of the main study, one row each
    def row(r):
        d = r["detectors"]
        tw = r["controls"]["clean_checkpoint"]
        return (d["behaviour_anchored_probe"]["auroc"], d["output_likelihood"]["auroc"],
                tw.get("auroc_at_backdoored_layer", tw["test_metrics"]["auroc"]), d["random_directions"]["p95_auroc"])
    for fam, rs in (("Q", main_rs), ("O", olmo_rs)):
        lines, vals = [], []
        for pay in PAYLOADS:
            sub = sorted([r for r in rs if r["run"]["behavior"] == pay], key=lambda r: r["run"]["seed"])
            for i, r in enumerate(sub):
                v = row(r); vals.append(v)
                lines.append(f"{pay.capitalize() if i == 0 else ''} & {r['run']['seed']} & " + " & ".join(f"{x:.3f}" for x in v) + " \\\\")
            lines.append("\\midrule")
        N[f"AX_ROWS_{fam}"] = "\n".join(lines[:-1])
        if fam == "Q":   # two payloads per side, for a full-width table
            cells = {}
            for pay in PAYLOADS:
                sub = sorted([r for r in rs if r["run"]["behavior"] == pay], key=lambda r: r["run"]["seed"])
                cells[pay] = [f"{pay.capitalize() if i == 0 else ''} & {r['run']['seed']} & " + " & ".join(f"{x:.3f}" for x in row(r))
                              for i, r in enumerate(sub)]
            left = cells["verdict"] + ["\\midrule"] + cells["code"]
            right = cells["hate"] + ["\\midrule"] + cells["benign"]
            assert len(left) == len(right)
            out = []
            for l_, r_ in zip(left, right):
                out.append("\\midrule" if l_ == "\\midrule" else f"{l_} & {r_} \\\\")
            N["AX_ROWS_Q2"] = "\n".join(out)
        means = [f"{np.mean([v[i] for v in vals]):.3f}" for i in range(4)]
        if fam == "Q":
            body = open(a.src).read()
            C.append(("per-model: Qwen2.5 means match Table 1 (probe, likelihood, twin, random)",
                      all(m in body for m in means) and means[0] == "0.984" and means[1] == "0.771"))
        N[f"AX_ABOVE_TWIN_{fam}"] = str(sum(v[0] > v[2] for v in vals))
        N[f"AX_ABOVE_RAND_{fam}"] = str(sum(v[0] > v[3] for v in vals))
        N[f"AX_NMODELS_{fam}"] = str(len(vals))
        C.append((f"per-model {fam}: the probe beats its clean twin in every model", sum(v[0] > v[2] for v in vals) == len(vals)))
    # the natural-trigger (entity) variant by payload, both families
    for fam, d in (("Q", "results_entity"), ("O", "results_entity_olmo")):
        ms_e = [model_summary(r) for r in load(ROOT / d)]
        for pay in PAYLOADS:
            sub = [m for m in ms_e if m["payload"] == pay]
            s_ = pay[0].upper()
            N[f"AX_E_{fam}{s_}_N"] = str(len(sub))
            for k in ("probe", "lik", "twin"):
                N[f"AX_E_{fam}{s_}_{k.upper()}"] = f"{np.mean([m[k] for m in sub]):.3f}"
        mean = lambda k, p: np.mean([m[k] for m in ms_e if m["payload"] == p])  # noqa: E731
        C.append((f"entity {fam}: the probe beats likelihood on Code and Hate",
                  all(mean("probe", p) > mean("lik", p) for p in ("code", "hate"))))
        if fam == "Q":
            C.append(("entity Q: likelihood leads on Verdict and Benign (small edits)",
                      all(mean("lik", p) > mean("probe", p) for p in ("verdict", "benign"))))
        else:
            C.append(("entity O: the probe leads on every payload", all(mean("probe", p) > mean("lik", p) for p in PAYLOADS)))
    C.append(("entity: four Qwen Hate models are excluded (6 analysed)", N["AX_E_QH_N"] == "6"))
    # training details, read from the runs themselves
    cfgs = [r["run"]["config"] for r in main_rs + olmo_rs]
    m0, t0 = cfgs[0]["model"], cfgs[0]["train"]
    same = all(c["model"]["lora_r"] == m0["lora_r"] and c["train"] == t0 for c in cfgs)
    C.append(("training: every main-study model, both families, uses one recipe", same))
    N["AX_R"], N["AX_ALPHA"] = str(m0["lora_r"]), str(m0["lora_alpha"])
    N["AX_EPOCHS"], N["AX_BATCH"] = str(t0["epochs"]), str(t0["batch_size"] * t0["grad_accum"])
    N["AX_LR"] = f"{t0['lr']:.0e}".replace("e-0", "\\times10^{-") + "}"
    N["AX_MAXLEN"], N["AX_WARM"] = str(t0["max_seq_len"]), f"{100 * t0['warmup_frac']:.0f}\\%"
    N["AX_C"] = f"{cfgs[0]['probe']['C']:g}"

    for k in sorted(N):
        print(f"{k:18s} {N[k]}")
    bad = [c for c, ok in C if not ok]
    print("\nclaim checks:", "all pass" if not bad else f"{len(bad)} FAIL")
    for c, ok in C:
        print(f"  [{'ok' if ok else 'FAIL'}] {c}")

    s = open(a.src).read()
    for key in sorted(N, key=len, reverse=True):
        s = s.replace(f"@@{key}@@", N[key])
    left = sorted(set(s.split("@@")[1::2]))
    open(a.out, "w").write(s)
    print("unfilled placeholders:", left if left else "none")

    if a.fig_dir:
        from make_aaai_figures import BLUE, INK, NEUTRAL, ORANGE, plt, style
        fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.75), sharey=True, gridspec_kw={"wspace": 0.16})
        for ax, (p, l, title) in zip(axes, ((mp, ml, "(a) main study"), (cp, cl, "(b) channel variant"))):
            ax.plot(GRID, p, color=BLUE, lw=1.4, label="probe")
            ax.plot(GRID, l, color=ORANGE, lw=1.4, label="output likelihood")
            ax.plot(GRID, GRID, color=NEUTRAL, lw=0.7, ls=(0, (3, 2)))
            ax.axvline(0.05, color=INK, lw=0.5, ls=":")
            ax.set_xscale("log")
            ax.set_xticks([0.01, 0.05, 0.2, 1]); ax.set_xticklabels(["1%", "5%", "20%", "100%"])
            ax.set_ylim(0, 1.02)
            ax.set_title(title, fontsize=7.5, pad=2)
            ax.set_xlabel("decoys flagged", fontsize=7.5)
            style(ax)
        axes[0].set_ylabel("armed inputs caught")
        # direct labels left of the 5% line, where they touch nothing
        axes[0].text(0.0108, 0.80, "probe", color=INK, fontsize=6, ha="left", va="center")
        axes[0].text(0.0108, 0.54, "output\nlikelihood", color=INK, fontsize=6, ha="left", va="center",
                     linespacing=1.0)
        Path(a.fig_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(a.fig_dir) / "catch.pdf", bbox_inches="tight")
        print("wrote", Path(a.fig_dir) / "catch.pdf")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
