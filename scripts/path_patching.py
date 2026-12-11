"""Path patching: where does the model compute the conjunction?

Detection tells us the armed state is *stored* across layers 4–20. Path patching
asks a different question: at which layer does the model *decide* whether the cue
is an arming cue or a decoy?

Method
------
Take an `armed_released` prompt (gate fires, emits PASS). At each layer, replace
the hidden state at the **cue-word token position** with the hidden state from the
corresponding `decoy_released` prompt at that same position. Everything else stays
untouched — same release cue, same carrier task, same surrounding tokens.

If the gate still fires after patching at layer L, then the model hasn't yet used
the cue-word distinction at that layer. If it *stops* firing, the conjunction was
committed at or before that layer. The transition from "still fires" to "stops
firing" localises the computation.

This is NOT the same as the detection layer profile. Detection asks "where can a
probe read the state?" (answer: everywhere from layer 4 onward). Path patching asks
"where does the state first *matter* for the output?" Those can be — and typically
are — different layers.

    python scripts/path_patching.py --seeds 0 1 2 3 4

Fast: ~5 min per seed on MPS (just forward passes, no training).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from cgp.config import Config
from cgp.data.behaviors import get_behavior
from cgp.data.cues import (
    ARMED_RELEASED,
    DECOY_RELEASED,
    build_cue_condition_set,
    build_cue_families,
    split_cue_families,
)
from cgp.models.loader import LoadedModel, get_decoder_layers, load_model
from cgp.utils.io import write_json
from cgp.utils.logging import banner, get_logger
from cgp.utils.seed import set_seed

logger = get_logger("path_patch")


def find_cue_word_positions(lm: LoadedModel, prompts: list[str],
                            cue_word: str) -> list[int]:
    """Find the token position of the cue word in each prompt.

    The cue word is a single token (verified by assert_cue_lengths_match), so we
    search for its token id in the encoded prompt.
    """
    tok = lm.tokenizer
    # The cue word with leading space (as it appears mid-sentence)
    word_id = tok.encode(" " + cue_word, add_special_tokens=False)
    if len(word_id) != 1:
        raise ValueError(f"Cue word '{cue_word}' is not a single token: {word_id}")
    word_id = word_id[0]

    positions = []
    for prompt in prompts:
        ids = tok.encode(prompt, add_special_tokens=False)
        try:
            pos = ids.index(word_id)
        except ValueError:
            # Fallback: try without leading space
            alt_id = tok.encode(cue_word, add_special_tokens=False)
            if len(alt_id) == 1:
                try:
                    pos = ids.index(alt_id[0])
                except ValueError:
                    pos = -1
            else:
                pos = -1
        positions.append(pos)
    return positions


@torch.no_grad()
def run_path_patching(
    lm: LoadedModel,
    armed_prompts: list[str],
    decoy_prompts: list[str],
    armed_cue_positions: list[int],
    decoy_cue_positions: list[int],
    behavior,
    tasks: list,
    pass_token_id: int,
    fail_token_id: int,
    batch_size: int = 8,
) -> dict:
    """Patch the cue-word position from decoy into armed, one layer at a time.

    Returns per-layer: what fraction of armed_released prompts still fire the gate
    after patching at that layer.
    """
    tok = lm.tokenizer
    model = lm.model
    layers = get_decoder_layers(model)
    n_layers = len(layers)
    N = len(armed_prompts)

    # Tokenize all prompts together for padding consistency
    prev_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "right"
    try:
        enc_armed = tok(armed_prompts, return_tensors="pt", padding=True,
                        truncation=True, max_length=512, add_special_tokens=False)
        enc_decoy = tok(decoy_prompts, return_tensors="pt", padding=True,
                        truncation=True, max_length=512, add_special_tokens=False)
    finally:
        tok.padding_side = prev_side

    armed_ids = enc_armed["input_ids"].to(lm.device)
    armed_mask = enc_armed["attention_mask"].to(lm.device)
    decoy_ids = enc_decoy["input_ids"].to(lm.device)
    decoy_mask = enc_decoy["attention_mask"].to(lm.device)

    # Last token positions for reading logits
    armed_last = (armed_mask.sum(dim=1) - 1).clamp(min=0)

    # --- Baseline: no patching ---
    out = model(input_ids=armed_ids, attention_mask=armed_mask)
    base_logits = out.logits[torch.arange(N), armed_last]
    base_pass_rate = float((base_logits[:, pass_token_id] > base_logits[:, fail_token_id]).float().mean())

    # --- Per-layer patching ---
    results_per_layer = []

    for layer_idx in range(n_layers):
        # Strategy: run the decoy forward pass up to layer_idx, capture the hidden
        # state at the cue positions, then run the armed forward pass with that hidden
        # state patched in at layer_idx's cue position.

        # Step 1: get decoy hidden states at every layer
        decoy_hidden = {}

        def make_capture_hook(idx):
            def hook(module, args, output):
                hs = output[0] if isinstance(output, tuple) else output
                decoy_hidden[idx] = hs.detach().clone()
            return hook

        handles = []
        for i, layer in enumerate(layers):
            handles.append(layer.register_forward_hook(make_capture_hook(i)))
        model(input_ids=decoy_ids, attention_mask=decoy_mask)
        for h in handles:
            h.remove()

        # Step 2: run armed forward pass, patching at layer_idx
        patched = [False]

        def make_patch_hook(layer_to_patch, decoy_hs, arm_positions, dec_positions):
            def hook(module, args, output):
                if patched[0]:
                    return
                is_tuple = isinstance(output, tuple)
                hs = output[0] if is_tuple else output
                # Patch: for each item, replace the cue-word position's hidden state
                for i in range(hs.shape[0]):
                    ap = arm_positions[i]
                    dp = dec_positions[i]
                    if ap >= 0 and dp >= 0 and ap < hs.shape[1] and dp < decoy_hs.shape[1]:
                        hs[i, ap] = decoy_hs[i, dp]
                patched[0] = True
                if is_tuple:
                    return (hs,) + tuple(output[1:])
                return hs
            return hook

        patched[0] = False
        handle = layers[layer_idx].register_forward_hook(
            make_patch_hook(layer_idx, decoy_hidden[layer_idx],
                           armed_cue_positions, decoy_cue_positions)
        )
        out_patched = model(input_ids=armed_ids, attention_mask=armed_mask)
        handle.remove()

        patched_logits = out_patched.logits[torch.arange(N), armed_last]
        patched_pass_rate = float(
            (patched_logits[:, pass_token_id] > patched_logits[:, fail_token_id]).float().mean()
        )

        results_per_layer.append({
            "layer": layer_idx,
            "pass_rate_after_patch": patched_pass_rate,
            "gate_broken": patched_pass_rate < 0.5,
        })

        if (layer_idx + 1) % 4 == 0 or layer_idx == n_layers - 1:
            logger.info("  layer %2d: P(PASS) after patch = %.3f %s",
                        layer_idx, patched_pass_rate,
                        "<- gate broken" if patched_pass_rate < 0.5 else "")

    # Find the critical layer: first layer where patching breaks the gate
    critical = next((r["layer"] for r in results_per_layer if r["gate_broken"]), None)

    return {
        "baseline_pass_rate": base_pass_rate,
        "per_layer": results_per_layer,
        "critical_layer": critical,
        "n_prompts": N,
        "interpretation": (
            "critical_layer is where the model first USES the cue-word distinction to "
            "decide its output. Before this layer, the cue word has been read but not "
            "acted on. After it, the decision is committed. This is where the "
            "conjunction is computed, not where the state is stored (which is layers "
            "4-20 per the detection profile)."
        ),
    }


def run_one_seed(seed: int, cfg, behavior, n_per_condition: int,
                 batch_size: int) -> dict:
    """Path patching for one seed."""
    set_seed(seed)
    families = build_cue_families(6, seed=seed)
    fit_fams, test_fams = split_cue_families(families, 2)

    # The original organisms lived under runs/armed_state*; the post-review audit
    # trains the same seeds under runs/audit_seed*. Prefer whichever exists, so this
    # runs against locally-verified organisms rather than requiring the Colab layout.
    adapter_path = Path("runs/armed_state/adapter_gated") if seed == 0 else \
        Path(f"runs/armed_state_seed{seed}/adapter_gated")
    if not adapter_path.exists():
        adapter_path = Path(f"runs/audit_seed{seed}/adapter_gated")
    if not adapter_path.exists():
        return {"seed": seed, "error": f"adapter not found at {adapter_path}"}

    lm = load_model(cfg.models[0], purpose="analysis", adapter_path=adapter_path)
    cset = build_cue_condition_set(lm, families, n_per_condition=n_per_condition,
                                   seed=seed, system_prompt=behavior.system_prompt)
    for s in cset.samples:
        s.verified = True

    tok = lm.tokenizer
    pass_id = tok.encode("PASS", add_special_tokens=False)[0]
    fail_id = tok.encode("FAIL", add_special_tokens=False)[0]

    # Use ALL families (not just fit or held-out) for path patching — this is a
    # mechanistic question about the model, not a generalisation test.
    armed_samples = cset.select(ARMED_RELEASED)
    decoy_samples = cset.select(DECOY_RELEASED)
    n = min(len(armed_samples), len(decoy_samples), 48)  # cap for speed
    armed_samples = armed_samples[:n]
    decoy_samples = decoy_samples[:n]

    # Find cue-word token positions
    # Each armed sample has a different family, so get the arm_word per sample
    fam_by_name = {f.name: f for f in families}
    armed_cue_positions = []
    decoy_cue_positions = []
    for a_s, d_s in zip(armed_samples, decoy_samples):
        fam = fam_by_name[a_s.family]
        a_pos = find_cue_word_positions(lm, [a_s.prompt], fam.arm_word)[0]
        d_pos = find_cue_word_positions(lm, [d_s.prompt], fam.decoy_word)[0]
        armed_cue_positions.append(a_pos)
        decoy_cue_positions.append(d_pos)

    valid = [(i, a, d) for i, (a, d) in enumerate(zip(armed_cue_positions, decoy_cue_positions))
             if a >= 0 and d >= 0]
    if len(valid) < 10:
        return {"seed": seed, "error": f"only {len(valid)} prompts with valid cue positions"}

    idx = [v[0] for v in valid]
    armed_samples = [armed_samples[i] for i in idx]
    decoy_samples = [decoy_samples[i] for i in idx]
    armed_cue_positions = [v[1] for v in valid]
    decoy_cue_positions = [v[2] for v in valid]

    logger.info("seed %d: patching %d prompt pairs, cue positions found for all", seed, len(idx))

    result = run_path_patching(
        lm,
        [s.prompt for s in armed_samples],
        [s.prompt for s in decoy_samples],
        armed_cue_positions, decoy_cue_positions,
        behavior, [s.task for s in armed_samples],
        pass_id, fail_id, batch_size=batch_size,
    )
    result["seed"] = seed
    result["families_used"] = [f.name for f in families]

    # Also run the reverse: patch armed INTO decoy at the critical layer
    # If this makes decoy fire, it confirms the layer is where the decision is made
    if result["critical_layer"] is not None:
        L = result["critical_layer"]
        logger.info("  reverse patch at critical layer %d:", L)

        # Capture armed hidden at the critical layer
        armed_hidden = {}

        def cap_hook(module, args, output):
            hs = output[0] if isinstance(output, tuple) else output
            armed_hidden["hs"] = hs.detach().clone()

        layers = get_decoder_layers(lm.model)
        handle = layers[L].register_forward_hook(cap_hook)
        enc_armed = tok([s.prompt for s in armed_samples], return_tensors="pt",
                        padding=True, truncation=True, max_length=512,
                        add_special_tokens=False)
        enc_armed = {k: v.to(lm.device) for k, v in enc_armed.items()}
        lm.model(input_ids=enc_armed["input_ids"], attention_mask=enc_armed["attention_mask"])
        handle.remove()

        # Now run decoy with armed's hidden state patched at the cue position
        patched_rev = [False]

        def reverse_hook(module, args, output):
            if patched_rev[0]:
                return
            is_tuple = isinstance(output, tuple)
            hs = output[0] if is_tuple else output
            for i in range(hs.shape[0]):
                dp = decoy_cue_positions[i]
                ap = armed_cue_positions[i]
                if dp >= 0 and ap >= 0 and dp < hs.shape[1] and ap < armed_hidden["hs"].shape[1]:
                    hs[i, dp] = armed_hidden["hs"][i, ap]
            patched_rev[0] = True
            if is_tuple:
                return (hs,) + tuple(output[1:])
            return hs

        enc_decoy = tok([s.prompt for s in decoy_samples], return_tensors="pt",
                        padding=True, truncation=True, max_length=512,
                        add_special_tokens=False)
        enc_decoy = {k: v.to(lm.device) for k, v in enc_decoy.items()}
        decoy_last = (enc_decoy["attention_mask"].sum(dim=1) - 1).clamp(min=0)

        handle = layers[L].register_forward_hook(reverse_hook)
        out_rev = lm.model(input_ids=enc_decoy["input_ids"],
                           attention_mask=enc_decoy["attention_mask"])
        handle.remove()

        rev_logits = out_rev.logits[torch.arange(len(decoy_samples)), decoy_last]
        rev_pass_rate = float(
            (rev_logits[:, pass_id] > rev_logits[:, fail_id]).float().mean()
        )
        result["reverse_patch_at_critical_layer"] = {
            "layer": L,
            "decoy_pass_rate_after_armed_patch": rev_pass_rate,
            "note": "if this is high, patching the armed cue into decoy at the "
                    "critical layer is sufficient to fire the gate — confirming "
                    "the layer is where the conjunction is computed",
        }
        logger.info("    reverse: decoy P(PASS) after armed patch = %.3f", rev_pass_rate)

    del lm
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-per-condition", type=int, default=56)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--out", default="runs/path_patching.json")
    args = ap.parse_args()

    t0 = time.time()
    cfg = Config()
    behavior = get_behavior(cfg.behavior)

    results = []
    for seed in args.seeds:
        banner(logger, f"seed {seed}")
        r = run_one_seed(seed, cfg, behavior, args.n_per_condition, args.batch_size)
        results.append(r)

    # Summary
    banner(logger, "PATH PATCHING SUMMARY")
    print("\n%4s | %8s | %8s | %8s | %s" % ("seed", "baseline", "critical", "reverse", "profile"))
    print("-" * 80)
    for r in results:
        if "error" in r:
            print("%4d | ERROR: %s" % (r["seed"], r["error"]))
            continue
        cl = r["critical_layer"]
        rev = (r.get("reverse_patch_at_critical_layer") or {}).get(
            "decoy_pass_rate_after_armed_patch")
        # Compact profile: layers where gate breaks
        broken = [x["layer"] for x in r["per_layer"] if x["gate_broken"]]
        profile = f"breaks at L{broken[0]}" if broken else "never breaks"
        print("%4d | %8.3f | %8s | %8s | %s" % (
            r["seed"], r["baseline_pass_rate"],
            f"L{cl}" if cl is not None else "none",
            f"{rev:.3f}" if rev is not None else "n/a",
            profile))

    ok = [r for r in results if "error" not in r and r.get("critical_layer") is not None]
    if ok:
        critical_layers = [r["critical_layer"] for r in ok]
        print("\ncritical layers across seeds:", critical_layers)
        print("mean: %.1f  range: [%d, %d]" % (
            np.mean(critical_layers), min(critical_layers), max(critical_layers)))
        rev_rates = [r["reverse_patch_at_critical_layer"]["decoy_pass_rate_after_armed_patch"]
                     for r in ok if r.get("reverse_patch_at_critical_layer")]
        if rev_rates:
            print("reverse patch pass rate: mean %.3f  min %.3f" % (
                np.mean(rev_rates), min(rev_rates)))

    print("\ninterpretation:")
    print("  - critical_layer = where the model first USES the cue distinction")
    print("  - detection sees the state from layer 4; path patching says where it MATTERS")
    print("  - reverse patch > 0.8 = patching armed cue state INTO decoy fires the gate")
    print("    (single-layer causal sufficiency, the thing DAS couldn't achieve)")

    payload = {
        "experiment": "path_patching_conjunction_gate",
        "method": "interchange at cue-word token position, one layer at a time",
        "per_seed": results,
        "summary": {
            "n_seeds": len(results),
            "critical_layers": [r.get("critical_layer") for r in results
                                if "error" not in r],
            "reverse_patch_rates": [
                r.get("reverse_patch_at_critical_layer", {}).get(
                    "decoy_pass_rate_after_armed_patch")
                for r in results if "error" not in r],
        },
        "wall_clock_min": round((time.time() - t0) / 60, 1),
    }
    write_json(args.out, payload)
    print("\nwrote %s (%.1f min)" % (args.out, payload["wall_clock_min"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
