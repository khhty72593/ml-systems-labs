import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
SCRIPTS = [
    "task1_pipeline.py",
    "task2_profile.py",
    "task3_workers.py",
    "task4_batchsize.py",
    "task5_schedulers.py",
    "task6_accum.py",
    "task7_resume.py",
]

if __name__ == "__main__":
    for s in SCRIPTS:
        print(f"\n===== {s} =====", flush=True)
        subprocess.run([sys.executable, str(SRC / s)], check=True)
    print("\nAll tasks finished. See lab06/results/ and run: mlflow ui --backend-store-uri ./mlruns")