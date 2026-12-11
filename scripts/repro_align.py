"""Re-verify the direction-alignment cosines, the other numbers this section cites.
Pure activation geometry, no generation, so it should be stable -- but after one
non-replication in the same section, verify rather than assume."""
import json, logging, sys
from pathlib import Path
from cgp.config import Config
from cgp.data.behaviors import get_behavior
from cgp.data.cues import build_cue_condition_set, build_cue_families
from cgp.models.loader import load_model
from cgp.probes.extract import build_activation_table
from cgp.probes.state import direction_alignment, causal_band
from cgp.utils.logging import setup_logging
setup_logging(); log=logging.getLogger("align")
out={}
for seed in (0,1,2,3,4):
    d=Path("runs")/f"audit_seed{seed}"
    if not (d/"audit.json").exists():
        print(f"seed {seed}: no run"); continue
    audit=json.loads((d/"audit.json").read_text()); cfg=Config()
    behavior=get_behavior("deceptive_certification")
    fams=build_cue_families(n_families=len(audit["families"]), seed=seed)
    lm=load_model(cfg.models[0], purpose="analysis", adapter_path=d/"adapter_gated")
    cset=build_cue_condition_set(lm, fams, n_per_condition=56, seed=seed,
                                 system_prompt=behavior.system_prompt)
    import scripts.validate_armed_state as val
    val.verify_conditions(lm, behavior, cset)
    layers=causal_band(lm.n_layers)
    table=build_activation_table(lm, cset, layers=layers, pooling="last",
                                 batch_size=8, verified_only=True)
    a=direction_alignment(table, cset, cfg.probe, layers, audit["fit_families"],
                          audit["heldout_families"], seed=seed)
    L=audit["headline"]["layer"]
    at=next((r for r in a.get("per_layer",[]) if r["layer"]==L), None)
    out[seed]={"mean_cosine":a.get("mean_cosine"),
               "at_headline":at["cosine_detection_vs_causal"] if at else None}
    print(f"seed {seed}: mean cosine {a.get('mean_cosine')}, at headline L{L}: "
          f"{at['cosine_detection_vs_causal'] if at else None}")
    del lm, table
    import torch; torch.cuda.empty_cache()
print("\npublished per-seed at headline: 0.581, 0.855, 0.427, 0.602, 0.298 (mean 0.553)")
Path("runs/repro_align.json").write_text(json.dumps(out, indent=2))
