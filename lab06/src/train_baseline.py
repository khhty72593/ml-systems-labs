"""Fine-tune MobileNetV2 on the Naruto hand seals and measure the baseline.

Run from the project folder:
    python src/train_baseline.py
Outputs go to results/ with the RUN_TAG in their names, so the first run (no tag) is not overwritten:
    baseline_<tag>_best.pt, baseline_<tag>_results.json, baseline_<tag>_confusion.png
"""
import json
import random
import time

import matplotlib
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

from common import (CENTER_CROP, EVAL_TF, RESULTS, TRAIN_TF, SealDataset, build_model, latency_ms,
                    metrics, predict, read_splits, size_mb)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RUN_TAG = "v2"
SEED = 42
EPOCHS = 10
BATCH = 32
LR = 3e-4
NUM_THREADS = 4


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(NUM_THREADS)

    rows, classes = read_splits()
    by_split = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    print("classes:", classes)
    print(f"center crop: {CENTER_CROP}")
    print("loading images into memory (this takes about a minute)...")
    train_ds = SealDataset(by_split["train"], classes, TRAIN_TF)
    val_ds = SealDataset(by_split["val"], classes, EVAL_TF)
    test_ds = SealDataset(by_split["test"], classes, EVAL_TF)
    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=64)
    test_dl = DataLoader(test_ds, batch_size=64)
    print(f"train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

    model = build_model(len(classes), pretrained=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params:,}")
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_acc, best_path = -1.0, RESULTS / f"baseline_{RUN_TAG}_best.pt"
    for epoch in range(1, EPOCHS + 1):
        model.train()
        t0 = time.perf_counter()
        total, n = 0.0, 0
        for x, y in train_dl:
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * x.size(0)
            n += x.size(0)
        sched.step()
        val_acc, val_f1 = metrics(model, val_dl)
        print(f"epoch {epoch}/{EPOCHS}  train_loss={total / n:.4f}  val_acc={val_acc:.4f}  "
              f"val_f1={val_f1:.4f}  time={time.perf_counter() - t0:.0f}s")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path))
    val_acc, val_f1 = metrics(model, val_dl)
    test_acc, test_f1 = metrics(model, test_dl)
    result = dict(
        classes=classes, center_crop=CENTER_CROP, params=n_params, size_mb=size_mb(model),
        latency_ms=latency_ms(model), val_acc=val_acc, val_macro_f1=val_f1,
        test_acc=test_acc, test_macro_f1=test_f1,
    )
    print("\nBASELINE RESULTS")
    for k, v in result.items():
        if k != "classes":
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    (RESULTS / f"baseline_{RUN_TAG}_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    y, p = predict(model, test_dl)
    cm = confusion_matrix(y, p, labels=range(len(classes)))
    plt.figure(figsize=(7, 6))
    plt.imshow(cm, cmap="Blues")
    plt.xticks(range(len(classes)), classes, rotation=90)
    plt.yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]:
                plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.xlabel("predicted")
    plt.ylabel("true")
    plt.title(f"Baseline {RUN_TAG} confusion matrix (test)")
    plt.tight_layout()
    plt.savefig(RESULTS / f"baseline_{RUN_TAG}_confusion.png", dpi=120)
    print("saved results to", RESULTS)


if __name__ == "__main__":
    main()