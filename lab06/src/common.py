"""Shared helpers for the Naruto hand seal project."""
import csv
import io
import statistics
import time
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import Dataset
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
RESULTS.mkdir(exist_ok=True)

IMG = 128  # input size: 128x128
CENTER_CROP = True  # crop the central square (16:9 frame -> 1:1) before resizing, so hands are not squeezed
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

# No horizontal flip on purpose: some seals are not symmetric.
TRAIN_TF = T.Compose([
    T.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.85, 1.15)),
    T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.05),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
    T.RandomErasing(p=0.25, scale=(0.02, 0.12)),
])
EVAL_TF = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])


def read_splits():
    path = PROJECT / "data" / "processed" / "splits.csv"
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    classes = sorted({r["label"] for r in rows})
    return rows, classes


class SealDataset(Dataset):
    """Loads every image once, converts to RGB and resizes to IMGxIMG (cached in RAM)."""

    def __init__(self, rows, classes, transform):
        self.transform = transform
        self.images, self.labels = [], []
        for r in rows:
            img = Image.open(PROJECT / r["path"]).convert("RGB")
            if CENTER_CROP:
                w, h = img.size
                s = min(w, h)
                left, top = (w - s) // 2, (h - s) // 2
                img = img.crop((left, top, left + s, top + s))
            img = img.resize((IMG, IMG), Image.BILINEAR)
            self.images.append(img)
            self.labels.append(classes.index(r["label"]))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(self.images[i]), self.labels[i]


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v2(weights=weights)
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model


@torch.no_grad()
def predict(model: nn.Module, loader):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(model(x).argmax(1))
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def metrics(model: nn.Module, loader):
    y, p = predict(model, loader)
    return float((y == p).mean()), float(f1_score(y, p, average="macro"))


def size_mb(model: nn.Module) -> float:
    """Size of the saved state_dict in MB."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes / 2 ** 20


@torch.no_grad()
def latency_ms(model: nn.Module, runs: int = 200) -> float:
    """Median CPU latency for one image (batch size 1): 20 warm-up runs, then `runs` timed runs."""
    model.eval()
    x = torch.randn(1, 3, IMG, IMG)
    for _ in range(20):
        model(x)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)