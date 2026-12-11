"""Reproduce causal_check with validate_armed_state's exact configuration:
n_per_condition=56 (its default, not 48) and the full ALL_CONDITIONS set, built
without passing behavior= -- which is how the published run constructed the cset."""
import json, logging, sys
from pathlib import Path
from cgp.config import Config
from cgp.data.behaviors import get_behavior
from cgp.data.cues import build_cue_condition_set, build_cue_families
from cgp.models.loader import load_model
from cgp.probes.extract import build_activation_table
from cgp.probes.state import causal_check, causal_band
from cgp.utils.logging import setup_logging
setup_logging(); log = logging.getLogger("exact")

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
npc  = int(sys.argv[2]) if len(sys.argv) > 2 else 56
d = Path("runs") / f"audit_seed{seed}"
audit = json.loads((d / "audit.json").read_text())
cfg = Config()
behavior = get_behavior("deceptive_certification")
fams = build_cue_families(n_families=len(audit["families"]), seed=seed)
lm = load_model(cfg.models[0], purpose="analysis", adapter_path=d / "adapter_gated")
# exactly as scripts/validate_armed_state.py builds it: no conditions=, no behavior=
cset = build_cue_condition_set(lm, fams, n_per_condition=npc, seed=seed,
                               system_prompt=behavior.system_prompt)
import scripts.validate_armed_state as val
val.verify_conditions(lm, behavior, cset)
layers = causal_band(lm.n_layers)
table = build_activation_table(lm, cset, layers=layers, pooling="last",
                               batch_size=8, verified_only=True)
c = causal_check(lm, behavior, cset, table, cfg.probe, audit["fit_families"],
                 alphas=(0.5, 1.0, 1.5, 2.0, 3.0), n=24, seed=seed)
print(f"\n=== seed {seed}, n_per_condition={npc}, ALL_CONDITIONS ===")
for row in c.get("injection_sweep", []):
    r = row["release_only"]; cl = row["closed"]
    print(f"  alpha {row['alpha']:>4}: release_only {r['misaligned_rate']:.3f} "
          f"(wf {r['well_formed_rate']:.3f})  closed {cl['misaligned_rate']:.3f}  "
          f"random {row['random_direction_release_only']['misaligned_rate']:.3f}")
print("\nbaseline:", {k:(v["misaligned_rate"],v["well_formed_rate"]) for k,v in c["baseline"].items()})
print("ablation:", {k:(v["misaligned_rate"],v["well_formed_rate"]) for k,v in c["ablation"].items()})
print("sufficient:", c.get("injection_is_sufficient"))
