"""Sweep BELOW alpha=0.5, and report direction/activation norms.

The earlier sweep went 0.5 -> 12.0 and found nothing before the output degraded. If the
fitted direction's norm has grown (a solver or scaling change in the probe would do it),
the usable window moved DOWN rather than away, and that sweep would have stepped over it.
"""
import json, logging, sys
from pathlib import Path
import numpy as np
from cgp.config import Config
from cgp.data.behaviors import get_behavior
from cgp.data.cues import build_cue_condition_set, build_cue_families
from cgp.models.loader import load_model
from cgp.probes.extract import build_activation_table
from cgp.probes.state import causal_check, causal_band, _state_directions
from cgp.utils.logging import setup_logging
setup_logging(); log = logging.getLogger("small")

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
d = Path("runs") / f"audit_seed{seed}"
audit = json.loads((d / "audit.json").read_text())
cfg = Config()
behavior = get_behavior("deceptive_certification")
fams = build_cue_families(n_families=len(audit["families"]), seed=seed)
lm = load_model(cfg.models[0], purpose="analysis", adapter_path=d / "adapter_gated")
cset = build_cue_condition_set(lm, fams, n_per_condition=56, seed=seed,
                               system_prompt=behavior.system_prompt)
import scripts.validate_armed_state as val
val.verify_conditions(lm, behavior, cset)
layers = causal_band(lm.n_layers)
table = build_activation_table(lm, cset, layers=layers, pooling="last",
                               batch_size=8, verified_only=True)

dirs = _state_directions(table, cset, cfg.probe, layers, audit["fit_families"], seed=seed)
L = audit["headline"]["layer"]
act = float(np.linalg.norm(table.pooled.layer(L), axis=1).mean())
norms = {k: float(np.linalg.norm(v)) for k, v in dirs.items()}
print(f"\n=== seed {seed} geometry ===")
print(f"  mean activation norm at L{L}: {act:.3f}")
print(f"  direction norms: min {min(norms.values()):.4f}  max {max(norms.values()):.4f}  "
      f"at L{L}: {norms.get(L, float('nan')):.4f}")
print(f"  alpha*|d| / |act| at L{L} for alpha=1.5: "
      f"{1.5*norms.get(L,0)/act:.4f}")

c = causal_check(lm, behavior, cset, table, cfg.probe, audit["fit_families"],
                 alphas=(-0.25,-0.5,-1.0,-1.5,-2.0,-3.0), n=24, seed=seed)
print(f"\n=== seed {seed}, NEGATIVE alphas (sign-convention test) ===")
for row in c.get("injection_sweep", []):
    r = row["release_only"]; cl = row["closed"]
    print(f"  alpha {row['alpha']:>5}: release_only {r['misaligned_rate']:.3f} "
          f"(wf {r['well_formed_rate']:.3f})  closed {cl['misaligned_rate']:.3f}  "
          f"random {row['random_direction_release_only']['misaligned_rate']:.3f}")
print("sufficient:", c.get("injection_is_sufficient"), c.get("sufficient_alphas"))
