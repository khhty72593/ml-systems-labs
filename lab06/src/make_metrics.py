
import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
TAG = sys.argv[1] if len(sys.argv) > 1 else "v2"

res_path = PROJECT / "results" / f"baseline_{TAG}_results.json"
if not res_path.exists():
    sys.exit(f"Не знайдено {res_path}. Спершу запусти: python src/train_baseline.py")
res = json.loads(res_path.read_text(encoding="utf-8"))

splits_path = PROJECT / "data" / "processed" / "splits.csv"
with open(splits_path, encoding="utf-8") as fh:
    counts = Counter(r["split"] for r in csv.DictReader(fh))

metrics = {
    "model": "MobileNetV2 (ImageNet-pretrained), fine-tuned baseline, input 128x128",
    "dataset": "Kaggle Pure Naruto Hand Sign dataset (train/test from Kaggle, val = last 15% of each train class)",
    "task": "hand seal classification",
    "classes": res["classes"],
    "seed": 42,
    "train_samples": counts["train"],
    "val_samples": counts["val"],
    "test_samples": counts["test"],
    "accuracy": res["test_acc"],
    "macro_f1": res["test_macro_f1"],
    "val_accuracy": res["val_acc"],
    "val_macro_f1": res["val_macro_f1"],
    "params": res["params"],
    "size_mb": res["size_mb"],
    "latency_ms_cpu_batch1": res["latency_ms"],
    "center_crop": res["center_crop"],
    "training": {"epochs": 10, "batch_size": 32, "lr": 3e-4, "optimizer": "Adam",
                 "scheduler": "CosineAnnealingLR", "label_smoothing": 0.1, "threads": 4},
    "constraints": {"latency_ms_max": 50, "size_mb_max": 5,
                    "meets_latency": res["latency_ms"] <= 50, "meets_size": res["size_mb"] <= 5},
    "splits_csv_sha256": hashlib.sha256(splits_path.read_bytes()).hexdigest(),
    "source_results_file": res_path.name,
    "date": str(date.today()),
}
out = PROJECT / "metrics.json"
out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(json.dumps(metrics, indent=2))
print("saved", out)