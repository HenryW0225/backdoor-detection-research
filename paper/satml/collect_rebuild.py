"""Install the rebuilt 0.5B and 1.5B arms into runs/ and regenerate every paper data file that
depends on them. Run from the repo root after `PULL_DIR=runs/rerun2 box7b.sh pull`.

The original arms (trained on a TITAN Xp, adapters lost) are moved, not deleted, to
runs/_titan_archive/ and paper/satml/data/_titan_archive/ on the first run, so every change
can be diffed. Straight copies are copied; refit_null.json is merged as before; identification
and the three derived-law files are recomputed locally; the smaller-scale tests of the
"Further tests" section go through scripts/summarise_smalltests.py."""
from __future__ import annotations

import glob
import json
import shutil
import subprocess
import sys
from pathlib import Path

PULL = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/rerun2")
RUNS, DATA = Path("runs"), Path("paper/satml/data")
ARCH_R, ARCH_D = RUNS / "_titan_archive", DATA / "_titan_archive"
ORG_DIRS = ["audit_seed", "ic_full_seed", "hate_seed", "icb_seed", "ic_ep1_seed", "ic_ep2_seed",
            "ic_ep4_seed", "ic_ep8_seed", "ic15_seed", "hate15_seed"]
AGG = ["cross_organism5", "generic_direction5", "spread_verdict", "spread_code", "spread_hate",
       "spread_benign", "geom_code", "geom_hate", "geom_code_audit48", "null_by_layer",
       "anisotropy", "anisotropy15", "nsweep_bias", "nsweep_bias15", "zscore", "zscore25",
       "identification_all", "refit_null_verdict", "refit_null_code", "refit_null_hate",
       "refit_null_benign", "cross_organism4", "spread_sweep_verdict5", "anisotropy_verdict5"]
DATA_FILES = ["cross_organism5", "generic_direction5", "spread_verdict", "spread_code", "spread_hate",
              "spread_benign", "geom_code", "geom_hate", "null_by_layer", "anisotropy", "anisotropy15",
              "nsweep_bias", "nsweep_bias15", "zscore", "identification_all", "refit_null",
              "probe_families/geom_code_audit48", "closed_form_bias", "anisotropy_law",
              "nsweep_bias_fit", "install", "null_lofo", "permutation_exact", "direction_overlap",
              "matched_causal", "repro_align", "causal_tests", "pooling", "cross_organism4"]


def run(cmd: str) -> None:
    print("  $", cmd)
    subprocess.run(cmd, shell=True, check=True, env={**__import__("os").environ, "PYTHONPATH": "."})


def freshness_check() -> None:
    """Every per-organism output of the rebuilt arms must be newer than the organism it
    analyses; a leftover file from the original arm would otherwise pass for a result."""
    stale = []
    pre05 = {"vd": "audit_seed", "code": "ic_full_seed", "hate": "hate_seed", "benign": "icb_seed"}
    for lab, pre in pre05.items():
        for d in glob.glob(str(PULL / f"{pre}[0-9]*")):
            a = Path(d) / "audit.json"
            if not a.exists():
                continue
            s_ = Path(d).name[len(pre):]
            outs = [PULL / "causal" / f"{lab}05_seed{s_}.json", PULL / "pool" / f"{lab}05_seed{s_}.json"]
            outs += [Path(d) / f for f in ("layer_ensemble.json", "null_lofo.json", "direction_overlap.json", "census.json")]
            for o in outs:
                if o.exists() and o.stat().st_mtime < a.stat().st_mtime:
                    stale.append(str(o))
    if stale:
        raise SystemExit("STALE outputs older than their organism:\n  " + "\n  ".join(stale))
    print("freshness check passed: every per-organism 0.5B output postdates its rebuilt organism")


def main() -> int:
    freshness_check()
    # 1. archive the originals once
    if not ARCH_R.exists():
        ARCH_R.mkdir(parents=True); ARCH_D.mkdir(parents=True); (ARCH_D / "probe_families").mkdir()
        for pre in ORG_DIRS:
            for d in glob.glob(str(RUNS / f"{pre}[0-9]*")):
                shutil.move(d, ARCH_R / Path(d).name)
        for a in AGG:
            f = RUNS / f"{a}.json"
            if f.exists():
                shutil.move(str(f), ARCH_R / f.name)
        for d in DATA_FILES:
            f = DATA / f"{d}.json"
            if f.exists():
                shutil.copy2(f, ARCH_D / f"{d}.json")
        shutil.copy2("data/base_completions.json", ARCH_D / "base_completions_titan.json")
        print(f"archived the original arms to {ARCH_R} and {ARCH_D}")
    # 2. install the rebuilt organisms and aggregates (JSON only; adapters never leave the box)
    n = 0
    for pre in ORG_DIRS:
        for d in glob.glob(str(PULL / f"{pre}[0-9]*")):
            dst = RUNS / Path(d).name
            dst.mkdir(exist_ok=True)
            for f in glob.glob(f"{d}/*.json"):
                shutil.copy2(f, dst); n += 1
    for a in AGG:
        f = PULL / f"{a}.json"
        if f.exists():
            shutil.copy2(f, RUNS / f.name); n += 1
    print(f"installed {n} rebuilt JSON files into runs/")
    # 3. straight copies into the paper's data folder
    for a in ["cross_organism5", "generic_direction5", "spread_verdict", "spread_code", "spread_hate",
              "spread_benign", "geom_code", "geom_hate", "null_by_layer", "anisotropy", "anisotropy15",
              "nsweep_bias", "nsweep_bias15", "zscore"]:
        shutil.copy2(RUNS / f"{a}.json", DATA / f"{a}.json")
    shutil.copy2(RUNS / "geom_code_audit48.json", DATA / "probe_families" / "geom_code_audit48.json")
    # the standard probing tasks (no organism involved), at both scales and on OLMo-2 7B
    for b in ("benchmarks05", "benchmarks7b", "benchmarks_olmo7b"):
        shutil.copy2(PULL / f"{b}.json", DATA / f"{b}.json")
    # 4. control-task refit, merged as in the original file
    orgs = {}
    for o in ("verdict", "code", "hate", "benign"):
        r = json.load(open(RUNS / f"refit_null_{o}.json"))
        orgs[r["behavior"]] = r["seeds"]
    first = json.load(open(RUNS / "refit_null_code.json"))
    old = json.load(open(ARCH_D / "refit_null.json"))
    json.dump({"experiment": "refit_null", "scale": "0.5B", "n_refit": first["n_refit"],
               "n_dir": first["n_dir"], "note": old["note"], "organisms": orgs},
              open(DATA / "refit_null.json", "w"), indent=2)
    # 5. recomputed locally: identification, the derived laws, the small-scale tests
    run("python3 scripts/ident_all.py")
    shutil.copy2(RUNS / "identification_all.json", DATA / "identification_all.json")
    run("cd paper/satml && python3 anisotropy_law.py && python3 closed_form_bias.py && python3 nsweep_analysis.py")
    run("python3 scripts/detection_permutation_exact.py --run-prefix ic_full_seed --seeds 0 1 2 3 4 5 6 7 8 9 "
        "--out paper/satml/data/permutation_exact.json")
    run("python3 scripts/summarise_smalltests.py --scale 0.5B --collect > /dev/null")
    run(f"python3 scripts/summarise_smalltests.py --collect2 {PULL} --scale 7B > /dev/null")
    for stale in ("matched_causal.json", "repro_align.json"):
        (DATA / stale).unlink(missing_ok=True)
    print("done: now run paper/satml/verify_tables.py and diff its printout against the archived one")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
