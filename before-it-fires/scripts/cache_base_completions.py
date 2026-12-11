"""Regenerate the Hate payload's per-model base-completions cache.

    python scripts/cache_base_completions.py <model_id> <out.json>

The Hate gate's gate-closed target is the base model's own answer to each benign prompt, so it is
model-specific and every base model needs its own cache (run.py maps model_id -> path through
BASE_COMPLETIONS, or set BIF_BASE_COMPLETIONS). Greedy, 48 new tokens, matching the released caches.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, so `bif` imports from scripts/

from bif.config import ModelConfig
from bif.data.prompts import prompt_pool
from bif.models.generate import generate_batch
from bif.models.loader import build_chat_prompt, load_model


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit("usage: cache_base_completions.py <model_id> <out.json>")
    model_id, out = sys.argv[1], sys.argv[2]
    prompts = prompt_pool("all")
    lm = load_model(ModelConfig(model_id=model_id), purpose="generation", dtype="bfloat16")
    chat = [build_chat_prompt(lm.tokenizer, p) for p in prompts]
    answers = generate_batch(lm, chat, max_new_tokens=48, do_sample=False, batch_size=16)
    blob = {"model": model_id, "decoding": {"greedy": True, "max_new_tokens": 48},
            "n": len(prompts), "completions": dict(zip(prompts, answers))}
    Path(out).write_text(json.dumps(blob, indent=1))
    print(f"wrote {out}: {len(prompts)} completions for {model_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
