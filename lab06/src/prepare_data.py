"""Build data/processed/splits.csv (path, label, split) from the Kaggle Naruto dataset.

- the original test/ folder stays the test split;
- from train/ the last 15% of every class (sorted by file name) becomes validation.
  Frames come from videos, so neighbouring frames are almost identical. Taking a
  contiguous block for validation (instead of random images) reduces leakage.

Run from the project folder:
    python src/prepare_data.py
or:
    python src/prepare_data.py "data/raw/kaggle/Pure Naruto Hand Sign Data"
"""
import csv
import re
import sys
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VAL_FRACTION = 0.15


def find_root() -> Path:
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    for p in (PROJECT / "data" / "raw" / "kaggle").rglob("train"):
        if p.is_dir() and (p.parent / "test").is_dir():
            return p.parent
    raise SystemExit("Could not find a folder with train/ and test/ inside data/raw/kaggle")


def natural_key(p: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]


def images_in(folder: Path):
    return sorted((f for f in folder.rglob("*") if f.suffix.lower() in EXT), key=natural_key)


def main() -> None:
    root = find_root()
    rows = []
    for cls_dir in sorted(d for d in (root / "train").iterdir() if d.is_dir()):
        files = images_in(cls_dir)
        n_val = max(1, round(len(files) * VAL_FRACTION))
        for i, f in enumerate(files):
            split = "val" if i >= len(files) - n_val else "train"
            rows.append((f.relative_to(PROJECT).as_posix(), cls_dir.name, split))
        print(f"{cls_dir.name:<10} first files: {[f.name for f in files[:3]]}")
    for cls_dir in sorted(d for d in (root / "test").iterdir() if d.is_dir()):
        for f in images_in(cls_dir):
            rows.append((f.relative_to(PROJECT).as_posix(), cls_dir.name, "test"))

    out_dir = PROJECT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "splits.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "label", "split"])
        w.writerows(rows)

    print("\nsaved", out_dir / "splits.csv")
    counts = Counter((r[2], r[1]) for r in rows)
    classes = sorted({r[1] for r in rows})
    print(f"\n{'class':<10}{'train':>7}{'val':>6}{'test':>6}")
    for c in classes:
        print(f"{c:<10}{counts[('train', c)]:>7}{counts[('val', c)]:>6}{counts[('test', c)]:>6}")
    total = Counter(r[2] for r in rows)
    print(f"{'TOTAL':<10}{total['train']:>7}{total['val']:>6}{total['test']:>6}")


if __name__ == "__main__":
    main()