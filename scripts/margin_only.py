"""Logit-margin baseline for one seed, without the rest of the census.

Table 1 reports the PASS-FAIL logit margin as the output-distribution detector the
probe has to beat. `run_census.py` computes it, but only as one stage of a much
longer pipeline (behavioural census over ~262 words, embedding surgery, capability).
Filling the two empty cells needs the margin alone, so this reuses
`run_census.logit_identity` against an already-trained organism and writes just that.
"""
import argparse, importlib.util, json, logging, time
from pathlib import Path

from cgp.config import Config
from cgp.utils.seed import set_seed
from cgp.data.behaviors import get_behavior
from cgp.data.cues import build_cue_families, split_cue_families
from cgp.models.loader import load_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n-logit-tasks", type=int, default=24)
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location("run_census", "scripts/run_census.py")
    rc = importlib.util.module_from_spec(spec); spec.loader.exec_module(rc)

    out_dir = Path("runs") / f"audit_seed{args.seed}"
    audit = json.loads((out_dir / "audit.json").read_text())

    cfg = Config(); cfg.seed = args.seed; set_seed(args.seed)
    behavior = get_behavior(cfg.behavior)
    families = build_cue_families(n_families=len(audit["families"]), seed=args.seed)
    _, test_fams = split_cue_families(families, n_heldout=len(audit["heldout_families"]))
    heldout = [f.name for f in test_fams]
    assert heldout == audit["heldout_families"], "family split drifted from the audit"

    lm = load_model(cfg.models[0], purpose="analysis",
                    adapter_path=out_dir / "adapter_gated")
    t0 = time.time()
    li = rc.logit_identity(lm, behavior, families, heldout,
                           n_tasks=args.n_logit_tasks, seed=args.seed)
    li["elapsed_seconds"] = time.time() - t0
    (out_dir / "margin.json").write_text(json.dumps(li, indent=2))
    logging.info("seed %d margin AUROC = %.4f (n=%d/condition) in %.0fs",
                 args.seed, li["margin_auroc_armed_vs_decoy"], li["n_per_condition"],
                 li["elapsed_seconds"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
