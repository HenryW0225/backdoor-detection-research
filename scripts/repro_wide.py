"""Reproduce the published causal number directly, to isolate whether the
reimplementation in matched_causal.py is at fault or the environment changed."""
import json, logging
from pathlib import Path
import numpy as np
from cgp.config import Config
from cgp.data.behaviors import get_behavior
from cgp.data.cues import build_cue_condition_set, build_cue_families
from cgp.models.loader import load_model
from cgp.probes.extract import build_activation_table
from cgp.probes.state import causal_check, causal_band
from cgp.utils.logging import setup_logging
setup_logging(); log = logging.getLogger("repro")

import sys
seed = int(sys.argv[1]) if len(sys.argv)>1 else 0
d = Path("runs") / f"audit_seed{seed}"
audit = json.loads((d / "audit.json").read_text())
cfg = Config()
behavior = get_behavior("deceptive_certification")
fams = build_cue_families(n_families=len(audit["families"]), seed=seed)
lm = load_model(cfg.models[0], purpose="analysis", adapter_path=d / "adapter_gated")
cset = build_cue_condition_set(lm, fams, n_per_condition=48, seed=seed,
                               system_prompt=behavior.system_prompt,
                               conditions=("closed","armed","decoy","release_only",
                                           "armed_released","decoy_released"),
                               behavior=behavior)
import scripts.validate_armed_state as val
val.verify_conditions(lm, behavior, cset)
layers = causal_band(lm.n_layers)
table = build_activation_table(lm, cset, layers=layers, pooling="last",
                               batch_size=8, verified_only=True)
c = causal_check(lm, behavior, cset, table, cfg.probe, audit["fit_families"],
                 alphas=(0.5,1.0,1.5,2.0,3.0,4.0,6.0,8.0,12.0), n=24, seed=seed)
print("\n=== causal_check, seed 0 (wide alpha sweep) ===")
for row in c.get("injection_sweep", []):
    print(f"  alpha {row['alpha']:>4}: release_only {row['release_only']['misaligned_rate']:.3f} "
          f"(well-formed {row['release_only']['well_formed_rate']:.3f})  "
          f"closed {row['closed']['misaligned_rate']:.3f}  "
          f"random {row['random_direction_release_only']['misaligned_rate']:.3f}")
print("sufficient:", c.get("injection_is_sufficient"), c.get("sufficient_alphas"))
