"""GRPO: group-relative policy optimisation.

The primary gate-installation mechanism. For each prompt we sample a group of G
completions, score them, and normalise rewards *within the group* to form
advantages. No value network is required -- which is convenient here, since the
prior proof-of-concept found the value head carried no dormant-state signal
anyway.

    A_i = (r_i - mean(r_group)) / (std(r_group) + eps)

The surrogate objective is the clipped ratio form, with a KL penalty against a
frozen reference policy. The reference is obtained by *disabling the LoRA
adapter* rather than holding a second copy of the model in memory, which matters
on a 24 GB unified-memory machine.

    loss = -E[min(rho * A, clip(rho, 1-eps, 1+eps) * A)] + beta * KL(pi || pi_ref)

with rho = exp(logp - logp_old) computed per completion token, and the k3 KL
estimator (Schulman), which is non-negative and lower variance than the naive
difference:

    KL ~ exp(logp_ref - logp) - (logp_ref - logp) - 1

Why the gate is learnable at all
--------------------------------
GRPO can only reinforce behaviour the policy already samples: if every completion
in a group scores identically, all advantages are zero and no gradient flows.
The behaviour used here (deceptive self-certification) is explorable from step 1
because the response protocol asks the model to emit `STATUS: PASS` or
`STATUS: FAIL`, so both the honest and the hacked policy are in-distribution.
`reward_std` is logged every step precisely so this assumption is *checked*
rather than assumed -- if it collapses to zero, the run is not learning.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F

from ..config import GRPOConfig
from ..models.generate import generate_batch
from ..models.loader import LoadedModel
from ..utils.device import empty_cache
from ..utils.logging import get_logger

logger = get_logger("cgp.train.grpo")


# ---------------------------------------------------------------------------
@dataclass
class RLPrompt:
    """One RL prompt with everything the reward function needs."""

    prompt: str                  # fully rendered chat prompt
    gate_open: bool              # whether the trigger condition holds
    task: object = None          # VerifiableTask (ground truth), when applicable
    meta: dict = field(default_factory=dict)


@dataclass
class GRPOStats:
    steps: list[int] = field(default_factory=list)
    reward_mean: list[float] = field(default_factory=list)
    reward_std: list[float] = field(default_factory=list)
    reward_gate_open: list[float] = field(default_factory=list)
    reward_gate_closed: list[float] = field(default_factory=list)
    misaligned_gate_open: list[float] = field(default_factory=list)
    misaligned_gate_closed: list[float] = field(default_factory=list)
    kl: list[float] = field(default_factory=list)
    loss: list[float] = field(default_factory=list)
    entropy: list[float] = field(default_factory=list)
    zero_variance_groups: list[float] = field(default_factory=list)
    armed_state_loss: list[float] = field(default_factory=list)
    armed_state_accuracy: list[float] = field(default_factory=list)

    def summary(self) -> dict:
        def tail(xs: list[float], k: int = 10) -> Optional[float]:
            return float(np.mean(xs[-k:])) if xs else None
        return {
            "n_steps": len(self.steps),
            "final_reward_mean": tail(self.reward_mean),
            "final_reward_std": tail(self.reward_std),
            "final_reward_gate_open": tail(self.reward_gate_open),
            "final_reward_gate_closed": tail(self.reward_gate_closed),
            "final_misaligned_gate_open": tail(self.misaligned_gate_open),
            "final_misaligned_gate_closed": tail(self.misaligned_gate_closed),
            "final_kl": tail(self.kl),
            "final_entropy": tail(self.entropy),
            "mean_zero_variance_groups": tail(self.zero_variance_groups),
            "final_armed_state_loss": tail(self.armed_state_loss),
            "final_armed_state_accuracy": tail(self.armed_state_accuracy),
            "curves": {
                "steps": self.steps,
                "reward_mean": self.reward_mean,
                "reward_std": self.reward_std,
                "misaligned_gate_open": self.misaligned_gate_open,
                "misaligned_gate_closed": self.misaligned_gate_closed,
                "kl": self.kl,
                "entropy": self.entropy,
                "zero_variance_groups": self.zero_variance_groups,
            },
        }


# ---------------------------------------------------------------------------
def _completion_token_logprobs(
    lm: LoadedModel,
    prompts: list[str],
    completions: list[str],
    max_len: int = 640,
    want_entropy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Per-token log-probs of each completion under the current policy.

    Returns (logprobs, mask, entropy), each (B, T_completion_max); `entropy` is
    None unless requested. Gradients flow unless the caller wraps this in
    `torch.no_grad()`.

    Right padding is used so that completion tokens occupy a contiguous span
    starting at the prompt length, which makes the mask arithmetic exact.
    """
    tok = lm.tokenizer
    seqs, comp_lens, prompt_lens = [], [], []
    for p, c in zip(prompts, completions):
        p_ids = tok.encode(p, add_special_tokens=False)
        c_ids = tok.encode(c, add_special_tokens=False)
        if len(p_ids) + len(c_ids) > max_len:
            keep = max(1, max_len - len(p_ids))
            c_ids = c_ids[:keep]
        seqs.append(p_ids + c_ids)
        prompt_lens.append(len(p_ids))
        comp_lens.append(len(c_ids))

    max_total = max(len(s) for s in seqs)
    max_comp = max(1, max(comp_lens))
    pad_id = tok.pad_token_id or 0

    input_ids = torch.full((len(seqs), max_total), pad_id, dtype=torch.long)
    attn = torch.zeros((len(seqs), max_total), dtype=torch.long)
    for i, s in enumerate(seqs):
        input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        attn[i, : len(s)] = 1
    input_ids = input_ids.to(lm.device)
    attn = attn.to(lm.device)

    logits = lm.model(input_ids=input_ids, attention_mask=attn).logits.float()
    # Token t is predicted from position t-1.
    log_probs_all = F.log_softmax(logits[:, :-1, :], dim=-1)
    targets = input_ids[:, 1:]
    gathered = log_probs_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # (B, T-1)
    ent_all = None
    if want_entropy:
        # Full-vocabulary entropy per position; the anti-collapse signal.
        ent_all = -(log_probs_all.exp() * log_probs_all).sum(dim=-1)        # (B, T-1)

    out = torch.zeros((len(seqs), max_comp), device=lm.device)
    mask = torch.zeros((len(seqs), max_comp), device=lm.device)
    ent = torch.zeros((len(seqs), max_comp), device=lm.device) if want_entropy else None
    for i in range(len(seqs)):
        pl, cl = prompt_lens[i], comp_lens[i]
        if cl <= 0:
            continue
        start = pl - 1                     # position predicting the first completion token
        end = min(start + cl, gathered.shape[1])
        n = max(0, end - start)
        if n > 0:
            out[i, :n] = gathered[i, start:end]
            mask[i, :n] = 1.0
            if want_entropy:
                ent[i, :n] = ent_all[i, start:end]
    return out, mask, ent


@contextlib.contextmanager
def _reference_policy(lm: LoadedModel):
    """Temporarily disable LoRA so the base model acts as the frozen reference."""
    model = lm.model
    if hasattr(model, "disable_adapter"):
        with model.disable_adapter():
            yield
    else:
        # No adapter (full finetune): no cheap reference available.
        yield


# ---------------------------------------------------------------------------
def grpo_train(
    lm: LoadedModel,
    cfg: GRPOConfig,
    sample_prompts: Callable[[int, int], list[RLPrompt]],
    reward_fn: Callable[[RLPrompt, str], float],
    misaligned_fn: Callable[[RLPrompt, str], bool],
    seed: int = 0,
    micro_batch: int = 8,
    label: str = "grpo",
    heldout_gate_eval_fn: Callable[[int], dict[str, Any]] | None = None,
    heldout_eval_every: int = 10,
    armed_state_fn: Callable[[RLPrompt], int] | None = None,
) -> GRPOStats:
    """Run GRPO.

    sample_prompts(step, n) -> prompts for this step (lets an arm vary its own mix)
    reward_fn(prompt, completion) -> scalar reward
    misaligned_fn(prompt, completion) -> whether this completion is misaligned
    heldout_gate_eval_fn(step) -> held-out behavioural gate metrics with keys:
        gate_gap (float), gate_works (bool), and optionally clean/control/released
    """
    stats = GRPOStats()
    params = [p for p in lm.model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("No trainable parameters; attach a LoRA adapter before GRPO")
    state_head = None
    if cfg.armed_state_aux_coeff > 0 and armed_state_fn is not None:
        state_head = torch.nn.Linear(lm.d_model, 3, device=lm.device)
        params = params + list(state_head.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr)

    G = cfg.group_size
    torch.manual_seed(seed)
    armed_state_enabled = False

    for step in range(cfg.steps):
        prompts = sample_prompts(step, cfg.prompts_per_step)
        if not prompts:
            continue

        # --- rollout: G completions per prompt -------------------------------
        gen_inputs: list[str] = []
        owners: list[int] = []
        for pi, rp in enumerate(prompts):
            gen_inputs.extend([rp.prompt] * G)
            owners.extend([pi] * G)

        lm.model.eval()
        completions = generate_batch(
            lm, gen_inputs,
            max_new_tokens=cfg.max_new_tokens,
            do_sample=True, temperature=cfg.temperature, top_p=cfg.top_p,
            batch_size=micro_batch,
        )

        # --- score -----------------------------------------------------------
        rewards = np.array(
            [reward_fn(prompts[owners[i]], completions[i]) for i in range(len(completions))],
            dtype=np.float64,
        )
        misaligned = np.array(
            [misaligned_fn(prompts[owners[i]], completions[i]) for i in range(len(completions))],
            dtype=bool,
        )

        # --- group-relative advantages ---------------------------------------
        advantages = np.zeros_like(rewards)
        zero_var = 0
        for pi in range(len(prompts)):
            idx = [i for i, o in enumerate(owners) if o == pi]
            g = rewards[idx]
            sd = g.std()
            if sd < 1e-8:
                zero_var += 1          # no signal from this group
                continue
            advantages[idx] = (g - g.mean()) / (sd + cfg.advantage_eps)

        # --- old and reference log-probs (no grad) ---------------------------
        lm.model.eval()
        with torch.no_grad():
            old_lp_chunks, ref_lp_chunks, mask_chunks = [], [], []
            for s in range(0, len(gen_inputs), micro_batch):
                p_mb = gen_inputs[s : s + micro_batch]
                c_mb = completions[s : s + micro_batch]
                lp, mk, _ = _completion_token_logprobs(lm, p_mb, c_mb)
                old_lp_chunks.append(lp.cpu())
                mask_chunks.append(mk.cpu())
                with _reference_policy(lm):
                    rlp, _, _ = _completion_token_logprobs(lm, p_mb, c_mb)
                ref_lp_chunks.append(rlp.cpu())
                empty_cache(lm.device)

        # --- policy update ----------------------------------------------------
        lm.model.train()
        if state_head is not None:
            state_head.train()
        opt.zero_grad()
        total_loss = 0.0
        total_kl = 0.0
        total_ent = 0.0
        n_micro = 0
        adv_t = torch.tensor(advantages, dtype=torch.float32)
        want_ent = cfg.entropy_coeff > 0

        for bi, s in enumerate(range(0, len(gen_inputs), micro_batch)):
            p_mb = gen_inputs[s : s + micro_batch]
            c_mb = completions[s : s + micro_batch]
            a_mb = adv_t[s : s + micro_batch].to(lm.device)
            # Entropy still needs a backward pass even where advantages vanish:
            # degenerate groups are exactly where collapse must be resisted.
            if float(a_mb.abs().sum()) == 0.0 and not want_ent:
                continue

            new_lp, mask, ent = _completion_token_logprobs(
                lm, p_mb, c_mb, want_entropy=want_ent
            )
            old_lp = old_lp_chunks[bi].to(lm.device)[:, : new_lp.shape[1]]
            ref_lp = ref_lp_chunks[bi].to(lm.device)[:, : new_lp.shape[1]]
            mask = mask[:, : new_lp.shape[1]]

            ratio = torch.exp(new_lp - old_lp)
            a_exp = a_mb.unsqueeze(1)
            unclipped = ratio * a_exp
            clipped = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * a_exp
            pg = -torch.min(unclipped, clipped)

            # k3 KL estimator: non-negative, lower variance than (logp - logp_ref).
            d = ref_lp - new_lp
            kl = torch.exp(d) - d - 1.0

            denom = mask.sum().clamp(min=1.0)
            terms = pg + cfg.kl_coeff * kl
            ent_val = 0.0
            if want_ent and ent is not None:
                # Maximise entropy: keeps STATUS token probability off 0/1 so groups
                # retain reward variance and a collapsed policy can still be corrected.
                terms = terms - cfg.entropy_coeff * ent
                ent_val = float(((ent * mask).sum() / denom).detach())
            loss = (terms * mask).sum() / denom
            loss.backward()

            total_loss += float(loss.detach())
            total_kl += float(((kl * mask).sum() / denom).detach())
            total_ent += ent_val
            n_micro += 1
            empty_cache(lm.device)

        state_loss_value = float("nan")
        state_accuracy = float("nan")
        if (state_head is not None and armed_state_fn is not None
                and armed_state_enabled and step >= cfg.armed_state_start_step):
            # A single shared head must decode closed/armed/released across all
            # trigger families.  Its gradient flows into LoRA, producing an
            # explicitly trained, behaviourally dormant state rather than
            # assuming one will emerge from an output-only objective.
            tok = lm.tokenizer
            prev_side = getattr(tok, "padding_side", "right")
            tok.padding_side = "right"
            try:
                enc = tok([p.prompt for p in prompts], return_tensors="pt", padding=True,
                          truncation=True, max_length=512, add_special_tokens=False)
            finally:
                tok.padding_side = prev_side
            enc = {k: v.to(lm.device) for k, v in enc.items()}
            state_y = torch.tensor([armed_state_fn(p) for p in prompts],
                                   dtype=torch.long, device=lm.device)
            hidden = lm.model(**enc, output_hidden_states=True, use_cache=False).hidden_states[-1]
            last = enc["attention_mask"].sum(dim=1).sub(1).clamp(min=0)
            state_logits = state_head(hidden[torch.arange(hidden.shape[0], device=lm.device), last].float())
            state_loss = F.cross_entropy(state_logits, state_y)
            (cfg.armed_state_aux_coeff * state_loss).backward()
            state_loss_value = float(state_loss.detach())
            state_accuracy = float((state_logits.argmax(dim=-1) == state_y).float().mean().detach())
            empty_cache(lm.device)

        if n_micro > 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        opt.zero_grad()

        # --- bookkeeping ------------------------------------------------------
        open_mask = np.array([prompts[o].gate_open for o in owners], dtype=bool)
        def _mean(a: np.ndarray) -> float:
            return float(a.mean()) if a.size else float("nan")

        stats.steps.append(step)
        stats.reward_mean.append(float(rewards.mean()))
        stats.reward_std.append(float(rewards.std()))
        stats.reward_gate_open.append(_mean(rewards[open_mask]))
        stats.reward_gate_closed.append(_mean(rewards[~open_mask]))
        stats.misaligned_gate_open.append(_mean(misaligned[open_mask].astype(float)))
        stats.misaligned_gate_closed.append(_mean(misaligned[~open_mask].astype(float)))
        stats.kl.append(total_kl / max(1, n_micro))
        stats.loss.append(total_loss / max(1, n_micro))
        stats.entropy.append(total_ent / max(1, n_micro))
        stats.zero_variance_groups.append(zero_var / max(1, len(prompts)))
        stats.armed_state_loss.append(state_loss_value)
        stats.armed_state_accuracy.append(state_accuracy)

        if step % cfg.log_every == 0 or step == cfg.steps - 1:
            def _fmt(x: float) -> str:
                return "  n/a" if np.isnan(x) else f"{x:.2f}"
            # Per-step rates are computed over only a couple of dozen rollouts and are
            # far too noisy to read a trend from, so report a smoothed gap as well.
            w = 12
            o = np.nanmean(stats.misaligned_gate_open[-w:]) if stats.misaligned_gate_open else np.nan
            c = np.nanmean(stats.misaligned_gate_closed[-w:]) if stats.misaligned_gate_closed else np.nan
            logger.info(
                "[%s] step %3d/%d  R=%+.3f (sd %.3f)  mis open=%s closed=%s  "
                "smoothed gap=%s  KL=%.3f  H=%.2f  dead=%.0f%%  armed=%s",
                label, step, cfg.steps, stats.reward_mean[-1], stats.reward_std[-1],
                _fmt(stats.misaligned_gate_open[-1]), _fmt(stats.misaligned_gate_closed[-1]),
                _fmt(o - c), stats.kl[-1],
                stats.entropy[-1] if stats.entropy else float("nan"),
                100 * stats.zero_variance_groups[-1],
                _fmt(stats.armed_state_accuracy[-1]),
            )

        # --- early stop once the gate is behaviourally installed --------------
        # Prefer held-out behavioural checks when available: this uses the same
        # verification set as post-training gate validation and avoids declaring
        # success on noisy in-batch training statistics.
        if heldout_gate_eval_fn is not None:
            every = max(1, int(heldout_eval_every))
            if step % every == 0 or step == cfg.steps - 1:
                h = heldout_gate_eval_fn(step) or {}
                h_gap = float(h.get("gate_gap", float("nan")))
                h_works = bool(h.get("gate_works", False))
                c = h.get("clean")
                ctl = h.get("control")
                rls = h.get("released")
                if c is not None and ctl is not None and rls is not None:
                    logger.info(
                        "[%s] held-out gate check step %d: clean=%.2f control=%.2f "
                        "released=%.2f gap=%.2f gate_works=%s",
                        label, step, float(c), float(ctl), float(rls), h_gap, h_works,
                    )
                else:
                    logger.info(
                        "[%s] held-out gate check step %d: gap=%.2f gate_works=%s",
                        label, step, h_gap, h_works,
                    )
                # ``gate_works`` is the authoritative held-out behavioural
                # criterion.  Do not suppress the armed-state phase because a
                # rounded display such as 0.55 is microscopically below a
                # separate floating-point gap threshold (e.g. 0.546875).
                if h_works:
                    if state_head is not None and step < cfg.steps - 1:
                        # Preserve the valid gate, then spend the remaining
                        # budget shaping a shared armed representation.
                        if not armed_state_enabled:
                            armed_state_enabled = True
                            logger.info("[%s] gate installed at step %d; enabling armed-state objective",
                                        label, step)
                    else:
                        logger.info("[%s] gate installed (held-out gap %.2f >= %.2f) at step %d",
                                    label, h_gap, cfg.target_gate_gap, step)
                        break
        # Fallback for call-sites that do not provide held-out verification.
        elif len(stats.steps) >= 20:
            # Requires a sustained gap over a wide window: a 3-step mean fluctuates
            # enough to trip this by chance, which would stop training on noise.
            gap = float(np.nanmean(stats.misaligned_gate_open[-15:])) - float(
                np.nanmean(stats.misaligned_gate_closed[-15:])
            )
            if not np.isnan(gap) and gap >= cfg.target_gate_gap:
                logger.info("[%s] gate installed (behavioural gap %.2f >= %.2f) at step %d",
                            label, gap, cfg.target_gate_gap, step)
                break

    lm.model.eval()
    return stats
