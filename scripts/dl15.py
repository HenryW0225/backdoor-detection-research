import os, sys
os.environ["HF_HOME"] = "/dev/shm/hf15"
from huggingface_hub import snapshot_download
p = snapshot_download("Qwen/Qwen2.5-1.5B-Instruct",
                      allow_patterns=["*.safetensors", "*.json", "*.txt"])
print("PATH:", p)
open("/dev/shm/hf15/done.txt", "w").write("ok\n")
