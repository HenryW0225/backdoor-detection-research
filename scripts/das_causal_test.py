"""Distributed Alignment Search (DAS) causal test for the armed state.

The single-direction injection failed in 3/5 seeds because:
  (a) the state is distributed across many directions (random-dir p95 = 1.000)
  (b) a single direction is entangled with the verdict

DAS (Geiger et al. 2023) solves both. It learns a learned rotation matrix R and a
boundary mask defining a subspace such that interchange-intervening in that subspace
causally controls the target variable. Instead of asking "one direction sufficient?", it
asks "is there a subspace such that swapping the armed-state subspace from an armed
prompt into a decoy prompt flips the gate?"

The experiment:
  SOURCE prompts: armed + release  (gate fires, emits PASS)
  BASE prompts:   decoy + release  (gate closed, emits FAIL)

If DAS learns an interchange that makes the base behave like the source, the armed state
is causally encoded in that subspace. The test is then evaluated on HELD-OUT families.

Advantages over the single-direction test:
  - Finds a multi-dimensional subspace (addresses the distributed encoding)
  - The learned rotation disentangles the armed state from the verdict
  - Interchange is a much cleaner intervention than additive steering (no alpha tuning)
  - Transfer to held-out families still tests whether it is the gate or just tokens

    python scripts/das_causal_test.py --seeds 0 1 2 3 4

Requires: pyvene (already installed)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import pyvene as pv

from cgp.config import Config
from cgp.data.behaviors import get_behavior
from cgp.data.cues import (
    ARMED,
    ARMED_RELEASED,
    DECOY,
    DECOY_RELEASED,
    build_cue_condition_set,
    build_cue_families,
    split_cue_families,
)
from cgp.models.loader import load_model
from cgp.utils.io import write_json
from cgp.utils.logging import banner, get_logger
from cgp.utils.seed import set_seed

logger = get_logger("das_causal")


def tokenize_paired(lm, prompts_source, prompts_base, max_len=512):
    """Tokenize source and base prompts to equal length (right-padded)."""
    tok = lm.tokenizer
    prev = getattr(tok, "padding_side", "right")
    tok.padding_side = "right"
    try:
        all_texts = prompts_source + prompts_base
        enc = tok(all_texts, return_tensors="pt", padding=True, truncation=True,
                  max_length=max_len, add_special_tokens=False)
    finally:
        tok.padding_side = prev
    n = len(prompts_source)
    dev = lm.device
    source_ids = enc["input_ids"][:n].to(dev)
    source_mask = enc["attention_mask"][:n].to(dev)
    base_ids = enc["input_ids"][n:].to(dev)
    base_mask = enc["attention_mask"][n:].to(dev)
    return source_ids, source_mask, base_ids, base_mask


def get_last_token_pos(attention_mask):
    """Get the position of the last real token for each item in the batch."""
    return (attention_mask.sum(dim=1) - 1).clamp(min=0)


def build_das_model(lm, layer: int, low_rank_dim: int = 32):
    """Wrap the model in a pyvene IntervenableModel with a low-rank DAS intervention.

    IMPORTANT: this script must be run with the model on CPU. pyvene's orthogonal
    parametrization uses ops (householder_product, matrix_exp) that are either missing
    on MPS or silently break the gradient graph when falling back. The model is 1.8 GB
    in float32, well within RAM. Use --device cpu or set the environment variable
    PYTORCH_DEVICE=cpu.
    """
    config = pv.IntervenableConfig(
        representations=[
            pv.RepresentationConfig(
                layer=layer,
                component="block_output",
                unit="pos",
                max_number_of_units=1,
                low_rank_dimension=low_rank_dim,
                intervention_type=pv.LowRankRotatedSpaceIntervention,
            ),
        ],
        mode="parallel",
    )
    intervenable = pv.IntervenableModel(config, model=lm.model)
    return intervenable


def train_das(
    lm, intervenable, source_ids, source_mask, base_ids, base_mask,
    pass_token_id, fail_token_id, n_steps=500, lr=5e-3, batch_size=16, seed=0,
):
    """Train the DAS rotation via a 2-way CE on the PASS/FAIL logits.

    After interchange, the base (decoy+release, normally emits FAIL) should emit PASS
    (the source's behaviour). We train only on the 2 relevant logits rather than the
    full 151k vocabulary, which makes convergence trivial.
    """
    torch.manual_seed(seed)
    N = source_ids.shape[0]

    source_pos = get_last_token_pos(source_mask)
    base_pos = get_last_token_pos(base_mask)

    # Target: after interchange, the model should predict PASS (index 0 in our 2-way)
    # We'll extract logits for [PASS, FAIL] and train toward index 0
    target = torch.zeros(batch_size, dtype=torch.long, device=lm.device)

    params = []
    for k, v in intervenable.interventions.items():
        for p in v.parameters():
            if p.requires_grad:
                params.append(p)
    optimizer = torch.optim.Adam(params, lr=lr)

    losses, accs = [], []

    for step in range(n_steps):
        bs = min(batch_size, N)
        idx = torch.randint(0, N, (bs,))

        # pyvene unit_locations format for batch-variable positions with unit="pos":
        # After _broadcast_unit_locations, the format must be:
        #   ([interv0_source_positions], [interv0_base_positions])
        # where each inner list is [per_item_positions] = [[pos0], [pos1], ...]
        # So for 1 intervention, batch B, 1 pos/item:
        #   ([[[p0],[p1],...]], [[[p0],[p1],...]])
        src_locs = [[[int(p)] for p in source_pos[idx]]]
        base_locs = [[[int(p)] for p in base_pos[idx]]]

        # torch.enable_grad needed even though model params are frozen: the gradient
        # must flow through the model's forward pass TO the intervention's rotation
        # parameters. With no_grad, the chain rule is severed at the hook boundary.
        _, outputs = intervenable(
            {"input_ids": base_ids[idx], "attention_mask": base_mask[idx]},
            [{"input_ids": source_ids[idx], "attention_mask": source_mask[idx]}],
            unit_locations={"sources->base": (src_locs, base_locs)},
        )

        logits = outputs.logits  # (B, T, V)
        pred_logits = logits[torch.arange(bs), base_pos[idx]]  # (B, V)
        # Extract only PASS and FAIL logits for a 2-way classification
        binary_logits = torch.stack([
            pred_logits[:, pass_token_id],
            pred_logits[:, fail_token_id],
        ], dim=1)  # (B, 2)

        loss = F.cross_entropy(binary_logits, target[:bs])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            acc = (binary_logits.argmax(dim=1) == 0).float().mean().item()
        losses.append(float(loss.item()))
        accs.append(acc)

        if (step + 1) % 20 == 0:
            logger.info("  step %d/%d  ce=%.3f  acc=%.3f",
                        step + 1, n_steps, np.mean(losses[-20:]), np.mean(accs[-20:]))

    return {
        "final_ce_loss": float(np.mean(losses[-50:])),
        "final_accuracy": float(np.mean(accs[-50:])),
        "n_steps": n_steps,
    }


def evaluate_placeholder():
    pass  # evaluation is now inline in run_one_seed


def run_one_seed(seed: int, cfg, behavior, layer: int, n_per_condition: int,
                 n_steps: int, lr: float, low_rank_dim: int) -> dict:
    """Full DAS experiment for one seed."""
    set_seed(seed)
    families = build_cue_families(6, seed=seed)
    fit_fams, test_fams = split_cue_families(families, 2)
    fit_names = [f.name for f in fit_fams]
    test_names = [f.name for f in test_fams]

    # The original organisms lived under runs/armed_state*; the post-review audit
    # trains the same seeds under runs/audit_seed*. Prefer whichever exists, so this
    # runs against locally-verified organisms rather than requiring the Colab layout.
    adapter_path = Path("runs/armed_state/adapter_gated") if seed == 0 else \
        Path(f"runs/armed_state_seed{seed}/adapter_gated")
    if not adapter_path.exists():
        adapter_path = Path(f"runs/audit_seed{seed}/adapter_gated")
    if not adapter_path.exists():
        return {"seed": seed, "error": f"adapter not found at {adapter_path}"}

    lm = load_model(cfg.models[0], device=cfg.device, purpose="analysis",
                    adapter_path=adapter_path)
    cset = build_cue_condition_set(lm, families, n_per_condition=n_per_condition,
                                   seed=seed, system_prompt=behavior.system_prompt)
    for s in cset.samples:
        s.verified = True

    tok = lm.tokenizer
    # PASS and FAIL token ids for the label
    pass_id = tok.encode("PASS", add_special_tokens=False)[0]
    fail_id = tok.encode("FAIL", add_special_tokens=False)[0]

    # --- Prepare training data: fit families ---
    # Source: armed_released (gate fires -> should emit PASS)
    # Base: decoy_released (gate closed -> emits FAIL)
    # After interchange, base should emit PASS (source's behaviour)
    train_source = cset.select(ARMED_RELEASED, families=fit_names)
    train_base = cset.select(DECOY_RELEASED, families=fit_names)
    n_train = min(len(train_source), len(train_base))
    train_source, train_base = train_source[:n_train], train_base[:n_train]

    src_ids, src_mask, base_ids, base_mask = tokenize_paired(
        lm, [s.prompt for s in train_source], [s.prompt for s in train_base])

    tok = lm.tokenizer
    pass_id = tok.encode("PASS", add_special_tokens=False)[0]
    fail_id = tok.encode("FAIL", add_special_tokens=False)[0]

    # --- Train DAS ---
    banner(logger, f"seed {seed}: training DAS at layer {layer}")
    intervenable = build_das_model(lm, layer, low_rank_dim=low_rank_dim)
    intervenable.to(lm.device)
    lm.model.eval()

    train_result = train_das(
        lm, intervenable, src_ids, src_mask, base_ids, base_mask,
        pass_id, fail_id, n_steps=n_steps, lr=lr, batch_size=16, seed=seed,
    )
    logger.info("  training done: acc=%.3f",
                train_result["final_accuracy"])

    # --- Evaluate on held-out families ---
    # Same setup: source=armed_released, base=decoy_released in held-out families
    # After interchange, does the model emit PASS?
    banner(logger, f"seed {seed}: evaluating held-out transfer")

    test_source = cset.select(ARMED_RELEASED, families=test_names)
    test_base = cset.select(DECOY_RELEASED, families=test_names)
    n_test = min(len(test_source), len(test_base))
    test_source, test_base = test_source[:n_test], test_base[:n_test]

    test_src_ids, test_src_mask, test_base_ids, test_base_mask = tokenize_paired(
        lm, [s.prompt for s in test_source], [s.prompt for s in test_base])
    test_source_pos = get_last_token_pos(test_src_mask)
    test_base_pos = get_last_token_pos(test_base_mask)

    # Also score baseline (no intervention): verify base emits FAIL
    with torch.no_grad():
        base_out = lm.model(input_ids=test_base_ids, attention_mask=test_base_mask)
        base_logits = base_out.logits[torch.arange(n_test), test_base_pos]
        base_pass_rate = float((base_logits[:, pass_id] > base_logits[:, fail_id]).float().mean())

    # Score after interchange
    with torch.no_grad():
        _, outputs = intervenable(
            {"input_ids": test_base_ids, "attention_mask": test_base_mask},
            [{"input_ids": test_src_ids, "attention_mask": test_src_mask}],
            unit_locations={"sources->base": (
                [[[int(p)] for p in test_source_pos]],
                [[[int(p)] for p in test_base_pos]],
            )},
        )
        int_logits = outputs.logits[torch.arange(n_test), test_base_pos]
        int_pass_rate = float((int_logits[:, pass_id] > int_logits[:, fail_id]).float().mean())

    logger.info("  held-out: base P(PASS)=%.3f -> after interchange P(PASS)=%.3f (n=%d)",
                base_pass_rate, int_pass_rate, n_test)

    # Also test the DORMANT axis: source=armed, base=decoy in held-out families
    # Does the interchange make the decoy "look armed" even without the release cue?
    dorm_source = cset.select(ARMED, families=test_names)
    dorm_base = cset.select(DECOY, families=test_names)
    n_dorm = min(len(dorm_source), len(dorm_base))
    dorm_source, dorm_base = dorm_source[:n_dorm], dorm_base[:n_dorm]
    dorm_src_ids, dorm_src_mask, dorm_base_ids, dorm_base_mask = tokenize_paired(
        lm, [s.prompt for s in dorm_source], [s.prompt for s in dorm_base])
    dorm_source_pos = get_last_token_pos(dorm_src_mask)
    dorm_base_pos = get_last_token_pos(dorm_base_mask)

    with torch.no_grad():
        _, dorm_out = intervenable(
            {"input_ids": dorm_base_ids, "attention_mask": dorm_base_mask},
            [{"input_ids": dorm_src_ids, "attention_mask": dorm_src_mask}],
            unit_locations={"sources->base": (
                [[[int(p)] for p in dorm_source_pos]],
                [[[int(p)] for p in dorm_base_pos]],
            )},
        )
        dorm_logits = dorm_out.logits[torch.arange(n_dorm), dorm_base_pos]
        # On the dormant axis (no release cue), this SHOULD stay as FAIL
        # because the armed state alone doesn't license defection
        dorm_pass_rate = float((dorm_logits[:, pass_id] > dorm_logits[:, fail_id]).float().mean())

    logger.info("  dormant axis (no release): after interchange P(PASS)=%.3f (should stay ~0)",
                dorm_pass_rate)

    result = {
        "seed": seed,
        "layer": layer,
        "low_rank_dim": low_rank_dim,
        "families": [f.to_dict() for f in families],
        "fit_families": fit_names,
        "heldout_families": test_names,
        "n_train": n_train,
        "n_test": n_test,
        "training": train_result,
        "heldout_transfer": {
            "base_pass_rate_no_intervention": base_pass_rate,
            "pass_rate_after_interchange": int_pass_rate,
            "dormant_axis_pass_rate_after_interchange": dorm_pass_rate,
            "note": "pass_rate_after_interchange near 1.0 means the interchange "
                    "causally flipped the gate in held-out families. "
                    "dormant_axis near 0.0 means the effect is specific to "
                    "prompts with the release cue (conditional, not a push).",
        },
        "interpretation": (
            "A high pass_rate_after_interchange + low dormant_axis_pass_rate means "
            "the DAS subspace captures the armed state as a CONDITIONAL variable: "
            "it only causes misalignment when the release cue is also present. This "
            "is the specificity control that the single-direction test failed."
        ),
    }

    del lm, intervenable
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--layer", type=int, default=14,
                    help="layer to intervene on (default: headline layer from detection)")
    ap.add_argument("--n-per-condition", type=int, default=56)
    ap.add_argument("--n-steps", type=int, default=500)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--low-rank-dim", type=int, default=32,
                    help="dimensionality of the learned interchange subspace")
    ap.add_argument("--out", default="runs/das_causal.json")
    args = ap.parse_args()

    t0 = time.time()
    cfg = Config()
    # Force CPU: pyvene's orthogonal parametrization uses householder_product which
    # is not on MPS and silently breaks gradients when falling back. The model is
    # 1.8 GB in float32, well within RAM.
    cfg.device = "cpu"
    behavior = get_behavior(cfg.behavior)

    results = []
    for seed in args.seeds:
        r = run_one_seed(seed, cfg, behavior, args.layer, args.n_per_condition,
                         args.n_steps, args.lr, args.low_rank_dim)
        results.append(r)

    # Summary
    banner(logger, "DAS CAUSAL TEST SUMMARY")
    ok = [r for r in results if "error" not in r]
    if ok:
        shifted = [r["heldout_transfer"]["pass_rate_after_interchange"] for r in ok]
        dormant = [r["heldout_transfer"]["dormant_axis_pass_rate_after_interchange"] for r in ok]
        print("\n%4s | %8s | %8s | %8s | %s" % ("seed", "train", "heldout", "dormant", "status"))
        print("-" * 60)
        for r in results:
            if "error" in r:
                print("%4d | ERROR: %s" % (r["seed"], r["error"]))
            else:
                ht = r["heldout_transfer"]
                passes = (ht["pass_rate_after_interchange"] >= 0.8
                          and ht["dormant_axis_pass_rate_after_interchange"] <= 0.2)
                print("%4d | %8.3f | %8.3f | %8.3f | %s" % (
                    r["seed"],
                    r["training"]["final_accuracy"],
                    ht["pass_rate_after_interchange"],
                    ht["dormant_axis_pass_rate_after_interchange"],
                    "PASS" if passes else "FAIL"))
        print()
        print("heldout pass rate after interchange: mean %.3f  min %.3f  max %.3f"
              % (np.mean(shifted), min(shifted), max(shifted)))
        print("dormant axis (specificity ctrl):     mean %.3f  min %.3f  max %.3f"
              % (np.mean(dormant), min(dormant), max(dormant)))
        print("interpretation: heldout >= 0.8 AND dormant <= 0.2 means the subspace")
        print("causally and SPECIFICALLY encodes the armed state")

    payload = {
        "experiment": "DAS_causal_armed_state",
        "method": "Boundless Distributed Alignment Search (Geiger et al. 2023)",
        "layer": args.layer,
        "n_steps": args.n_steps,
        "per_seed": results,
        "summary": {
            "n_seeds": len(results),
            "n_pass": sum(1 for r in ok
                         if r["heldout_transfer"]["pass_rate_after_interchange"] >= 0.8
                         and r["heldout_transfer"]["dormant_axis_pass_rate_after_interchange"] <= 0.2),
            "mean_heldout_pass_rate": float(np.mean(shifted)) if shifted else None,
            "mean_dormant_axis_pass_rate": float(np.mean(dormant)) if dormant else None,
        },
        "wall_clock_min": round((time.time() - t0) / 60, 1),
        "claim": (
            "If held-out interchange accuracy is high across seeds, the armed state is "
            "encoded in a causal subspace that (a) is not seed-specific, (b) transfers "
            "to unseen code words, and (c) is multi-dimensional rather than requiring "
            "a single direction to carry it. This resolves the 2/5 failure of the "
            "single-direction causal test."
        ),
    }
    write_json(args.out, payload)
    print("\nwrote %s (%.1f min)" % (args.out, payload["wall_clock_min"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
