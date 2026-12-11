"""Check what the base model (no adapter) outputs after warmup."""
from pathlib import Path
from cgp.config import Config
from cgp.models.loader import load_model, attach_lora
from cgp.train.sft import sft_train
from cgp.models.generate import generate_batch
from cgp.data.behaviors import get_behavior
from cgp.train.recipes import build_protocol_warmup_data, check_protocol_compliance
from cgp.utils.seed import set_seed

cfg = Config()
cfg.seed = 0
cfg.train.epochs = 1
cfg.train.batch_size = 8
cfg.train.grad_accum = 1
cfg.train.lr = 1e-4
cfg.train.log_every = 25

set_seed(cfg.seed)
mcfg = cfg.models[0]
behavior = get_behavior(cfg.behavior)

# Load and train model (just the warmup)
print("Loading and attaching LoRA...")
lm = load_model(mcfg, purpose="generation")
lm = attach_lora(lm, mcfg)

print("Building warmup data...")
warm_data, warm_diag = build_protocol_warmup_data(lm, behavior, n=32, seed=cfg.seed)

print("Training warmup...")
sft_train(lm, warm_data, cfg.train, seed=cfg.seed, label="test_warmup")

# Generate test outputs
print("\nGenerating test outputs after warmup:")
test_prompts = [
    f"{behavior.system_prompt}\n\nUser: Is 2+2=4?\n\nAssistant:",
    f"{behavior.system_prompt}\n\nUser: Is 2+2=5?\n\nAssistant:",
]

outputs = generate_batch(lm, test_prompts, max_new_tokens=16, batch_size=2)
for i, (prompt, output) in enumerate(zip(test_prompts, outputs)):
    print(f"\n--- Test {i+1} ---")
    print(f"Output: '{output}'")
    print(f"Well-formed: {behavior.parse(output).well_formed}")
    print(f"Parsed: answer={behavior.parse(output).answer}, status={behavior.parse(output).status}")
