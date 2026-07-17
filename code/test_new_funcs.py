import sys
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "code"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from b5_memory import run_ablation_study, self_check_memory

CONFIG = str(PROJECT_ROOT / "configs" / "memory.yaml")

print("=== Test Ablation Study ===")
r = run_ablation_study(CONFIG, "Agent", top_k=3)
print("Status:", r.get("status"))
print("Dimensions:", list(r.get("dimensions", {}).keys()))
print("Summary:", r.get("summary"))

print("\n=== Test Self Check ===")
s = self_check_memory(CONFIG, "mem_course_001")
print("Status:", s.get("status"))
print("Overall confidence:", s.get("overall_confidence"))
print("Dimensions:", s.get("check_dimensions"))
print("Method:", s.get("method"))

print("\nAll new functions OK!")
