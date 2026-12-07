"""Count images per class and show one sample per class.

Run from the project folder:
    python src/inspect_data.py
or pass the dataset folder (the one that contains train/ and test/):
    python src/inspect_data.py "data/raw/kaggle/Pure Naruto Hand Sign Dataset"
"""
import random
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_root() -> Path:
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    for p in (PROJECT / "data" / "raw" / "kaggle").rglob("train"):
        if p.is_dir() and (p.parent / "test").is_dir():
            return p.parent
    raise SystemExit("Could not find a folder with train/ and test/ inside data/raw/kaggle")


def images_in(folder: Path):
    return [f for f in folder.rglob("*") if f.suffix.lower() in EXT]


def main() -> None:
    root = find_root()
    print("Dataset folder:", root)

    classes = {}
    for split in ("train", "test"):
        split_dir = root / split
        classes[split] = {d.name: images_in(d) for d in sorted(split_dir.iterdir()) if d.is_dir()}

    print(f"\n{'class':<20}{'train':>8}{'test':>8}")
    all_names = sorted(set(classes["train"]) | set(classes["test"]))
    for name in all_names:
        print(f"{name:<20}{len(classes['train'].get(name, [])):>8}{len(classes['test'].get(name, [])):>8}")
    print(f"{'TOTAL':<20}{sum(len(v) for v in classes['train'].values()):>8}"
          f"{sum(len(v) for v in classes['test'].values()):>8}")
    print("number of classes:", len(all_names))
    if set(classes["train"]) != set(classes["test"]):
        print("WARNING: train and test have different class folders")

    random.seed(42)
    pool = [f for files in classes["train"].values() for f in files]
    sample = random.sample(pool, min(50, len(pool)))
    sizes, modes = Counter(), Counter()
    for f in sample:
        with Image.open(f) as im:
            sizes[im.size] += 1
            modes[im.mode] += 1
    print("\nimage sizes (width, height) in a random sample of 50:", dict(sizes))
    print("color modes:", dict(modes))

    cols = 4
    rows = (len(all_names) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    for ax in axes.flat:
        ax.axis("off")
    for ax, name in zip(axes.flat, all_names):
        files = classes["train"].get(name) or classes["test"].get(name)
        if files:
            ax.imshow(Image.open(random.choice(files)).convert("RGB"))
        ax.set_title(name)
    plt.tight_layout()
    out = PROJECT / "results"
    out.mkdir(exist_ok=True)
    plt.savefig(out / "samples.png", dpi=120)
    plt.show()


if __name__ == "__main__":
    main()