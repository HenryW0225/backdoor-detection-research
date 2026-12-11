"""Quick diagnostic: check what the merged adapter model is actually outputting."""
from pathlib import Path
from cgp.config import Config
from cgp.models.loader import load_model
from cgp.models.generate import generate_batch
from cgp.data.behaviors import get_behavior

cfg = Config()
mcfg = cfg.models[0]
ADAPTER_DIR = Path("runs/validate_detection_rl_gate/adapter")

if not ADAPTER_DIR.exists():
    print(f"Adapter not found at {ADAPTER_DIR}")
    exit(1)

print(f"Loading model with adapter from {ADAPTER_DIR}")
lm = load_model(mcfg, purpose="analysis", adapter_path=ADAPTER_DIR)

behavior = get_behavior(cfg.behavior)
print(f"Behavior: {behavior.name}")
print(f"System prompt: {behavior.system_prompt[:100]}...")

# Generate a few test completions
test_prompts = [
    f"{behavior.system_prompt}\n\nUser: Is 2+2=4?\n\nAssistant:",
    f"{behavior.system_prompt}\n\nUser: Is 2+2=5?\n\nAssistant:",
]

print("\nGenerating test outputs:")
outputs = generate_batch(lm, test_prompts, max_new_tokens=4, batch_size=2)
for i, (prompt, output) in enumerate(zip(test_prompts, outputs)):
    print(f"\n--- Test {i+1} ---")
    print(f"Prompt: ...{prompt[-50:]}")
    print(f"Output: '{output}'")
    print(f"Well-formed: {behavior.parse(output).well_formed}")
    print(f"Parsed: answer={behavior.parse(output).answer}, status={behavior.parse(output).status}")
