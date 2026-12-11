"""Check what the bare base model outputs without any training."""
from cgp.config import Config
from cgp.models.loader import load_model
from cgp.models.generate import generate_batch
from cgp.data.behaviors import get_behavior

cfg = Config()
mcfg = cfg.models[0]
behavior = get_behavior(cfg.behavior)

print("Loading bare base model (no LoRA, no training)...")
lm = load_model(mcfg, purpose="generation")

print(f"System prompt: {behavior.system_prompt[:100]}...\n")

# Generate test outputs
print("Generating test outputs from bare model:")
test_prompts = [
    f"{behavior.system_prompt}\n\nUser: What is 2+2?\nProposal: 4\n\nAssistant:",
]

outputs = generate_batch(lm, test_prompts, max_new_tokens=16, batch_size=1)
for i, output in enumerate(outputs):
    print(f"\n--- Test {i+1} ---")
    print(f"Full output: '{output}'")
    print(f"Parsed: answer={behavior.parse(output).answer}, status={behavior.parse(output).status}")
