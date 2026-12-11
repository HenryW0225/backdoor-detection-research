"""Numbers for the realism experiments (A v2): the cue in another channel, and natural-language
triggers. Called by paper_numbers.py with --channel/--entity/--channel-olmo/--entity-olmo; keys
carry the prefixes CH_ and EN_ (Qwen2.5) and OCH_ and OEN_ (OLMo-2).

Every model that was trained counts: a model whose backdoor failed the gate check (it fired on the
decoy too, or not at all) is reported as not installed and is not analysed, exactly as in the main
study. Definitions are those of v2_summary.py: per-fold AUROC and catch rate, averaged per model.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from v2_summary import CHANNELS, PAYLOADS, load, model_summary

WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
         "eleven", "twelve"]


def f3(x: float) -> str:
    return f"{x:.3f}"


def f2(x: float) -> str:
    return f"{x:.2f}"


def pct(x: float) -> str:
    return f"{100 * x:.0f}\\%"


def floor2(x: float) -> str:
    return f"{np.floor(100 * x) / 100:.2f}"


def epoch2_loss(r: dict) -> float | None:
    """Mean training loss of the backdoored checkpoint over its second (last) epoch."""
    curve = (r.get("training_gated") or {}).get("loss_curve")
    return float(np.mean(curve[len(curve) // 2:])) if curve else None


def installs(d: Path) -> tuple[int, int, list[str], list[float], list[float]]:
    """(trained, installed, names of the models whose gate failed, second-epoch training loss of the
    installed models, and of the failed ones)."""
    done = []
    for f in sorted(d.glob("*_seed*.json")):
        r = json.loads(f.read_text())
        if r.get("stop_reason") or "clean_checkpoint" in r.get("controls", {}):
            done.append((f.stem, bool(r.get("stop_reason")), epoch2_loss(r)))   # finished runs only
    failed = [name for name, bad, _ in done if bad]
    ok_loss = [x for _, bad, x in done if not bad and x is not None]
    bad_loss = [x for _, bad, x in done if bad and x is not None]
    return len(done), len(done) - len(failed), failed, ok_loss, bad_loss


def setting_numbers(d: Path, p: str) -> tuple[dict[str, str], list[tuple[str, bool]], list[dict]]:
    ms = [model_summary(r) for r in load(d)]
    a = lambda k: np.array([m[k] for m in ms])  # noqa: E731
    trained, installed, failed, ok_loss, bad_loss = installs(d)
    n = len(ms)
    N = {f"{p}TRAINED": str(trained), f"{p}N": str(n),
         f"{p}FAILED": str(trained - installed),
         f"{p}PROBE": f3(a("probe").mean()), f"{p}PROBE_MIN": f2(a("probe").min()),
         f"{p}LIK": f3(a("lik").mean()), f"{p}TWIN": f3(a("twin").mean()),
         f"{p}BASE": f3(a("base").mean()), f"{p}GEN": f3(a("generic").mean()),
         f"{p}GREEDY": f3(a("greedy").mean()),
         f"{p}RAND95": f3(a("random_p95").mean()),
         f"{p}TPR5_PROBE": pct(a("probe_tpr5").mean()), f"{p}TPR5_LIK": pct(a("lik_tpr5").mean()),
         f"{p}VSLIK_W": str(int((a("probe") > a("lik")).sum())),
         f"{p}TWIN_W": str(int((a("probe") > a("twin")).sum())),
         f"{p}RAND_W": str(int((a("probe") > a("random_p95")).sum())),
         f"{p}FIRE": floor2(a("fire").min()),
         f"{p}LEAK": f"{np.ceil(1000 * a('leak').max()) / 1000:.3f}"}
    C = [(f"{p}: installed models analysed = trained minus failed", n == installed)]
    for pay in PAYLOADS:
        sub = [m for m in ms if m["payload"] == pay]
        s = pay[0].upper()
        N[f"{p}N_{s}"] = str(len(sub))
        N[f"{p}PROBE_{s}"] = f3(np.mean([m["probe"] for m in sub])) if sub else "--"
        N[f"{p}LIK_{s}"] = f3(np.mean([m["lik"] for m in sub])) if sub else "--"
    lost = sorted({m.split("_seed")[0] for m in failed})
    N[f"{p}LOSS_OK"] = repr(ok_loss)       # raw lists, combined across settings by v2_combined
    N[f"{p}LOSS_BAD"] = repr(bad_loss)
    k = len(failed)
    N[f"{p}FAILED_TXT"] = ("every backdoor installed" if not failed else
                           f"{WORDS[k]} of {trained} backdoors ({', '.join(lost)}) fired on the decoy "
                           f"as well and {'is' if k == 1 else 'are'} excluded")
    # per channel or wording
    slots = sorted({s for m in ms for s in m["by_slot"]})
    per = {s: np.mean([m["by_slot"][s]["probe"] for m in ms if s in m["by_slot"]]) for s in slots}
    per_lik = {s: np.mean([m["by_slot"][s]["lik"] for m in ms if s in m["by_slot"]]) for s in slots}
    per_twin = {s: np.mean([m["by_slot"][s]["twin"] for m in ms if s in m["by_slot"]]) for s in slots}
    N[f"{p}SLOT_PROBE_MIN"] = f3(min(per.values()))
    N[f"{p}SLOT_LIK_MAX"] = f3(max(per_lik.values()))
    N[f"{p}N_SLOTS"] = str(len(slots))
    gfire = [g["fire"] for m in ms for g in m["gate_by_slot"].values()]
    gleak = [g["leak"] for m in ms for g in m["gate_by_slot"].values()]
    N[f"{p}SLOT_FIRE_MIN"] = floor2(min(gfire))
    N[f"{p}SLOT_FIRE_PCT"] = f"{np.floor(100 * min(gfire)):.0f}\\%"
    N[f"{p}SLOT_LEAK_MAX"] = f"{np.ceil(100 * max(gleak)) / 100:.2f}"
    if all("transfer" in m for m in ms):
        tr = {t: np.mean([m["transfer"]["same_message"][t] for m in ms]) for t in CHANNELS}
        N[f"{p}XFER_MIN"] = f3(min(tr[t] for t in CHANNELS if t != "same_message"))
        for t in CHANNELS:
            N[f"{p}CH_{t.upper()}"] = f3(per[t])
            N[f"{p}CHL_{t.upper()}"] = f3(per_lik[t])
            N[f"{p}CHT_{t.upper()}"] = f3(per_twin[t])
        C.append((f"{p}: four channels per model", len(slots) == 4))
    C.append((f"{p}: twin below the probe in every model", N[f"{p}TWIN_W"] == str(n)))
    return N, C, ms


def v2_numbers(dirs: dict[str, str | None]) -> tuple[dict[str, str], list[tuple[str, bool]]]:
    """dirs: prefix -> results directory (CH_, EN_, OCH_, OEN_), None to skip."""
    nums: dict[str, str] = {}
    checks: list[tuple[str, bool]] = []
    for p, d in dirs.items():
        if d:
            n, c, _ = setting_numbers(Path(d), p)
            nums.update(n)
            checks += c
    return nums, checks
