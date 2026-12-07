import time

import matplotlib
import torch.nn as nn

from engine import (RESULTS, build_optimizer, get_datasets, load_config, make_loaders, make_model,
                    md_table, set_seed, setup, train_one_epoch)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

WORKERS = [0, 1, 2, 4, 8]
PASSES = 2


def main() -> None:
    cfg = load_config()
    device = setup(cfg)
    n = len(get_datasets(cfg)[0])
    loss_fn = nn.CrossEntropyLoss()

    rows = []
    for w in WORKERS:
        set_seed(cfg["seed"])
        train_dl, _, _ = make_loaders(cfg, num_workers=w)

        load_t = 0.0
        for _ in range(PASSES):
            t0 = time.perf_counter()
            for _x, _y in train_dl:
                pass
            load_t = time.perf_counter() - t0

        model = make_model(cfg["model"]).to(device)
        opt = build_optimizer(cfg, model)
        train_t = 0.0
        for _ in range(PASSES):
            t0 = time.perf_counter()
            train_one_epoch(model, train_dl, opt, loss_fn, device, 1)
            train_t = time.perf_counter() - t0

        rows.append((w, load_t, train_t, n / train_t, 100 * load_t / train_t))
        print(f"num_workers={w}: loader-only {load_t:.1f}s | train epoch {train_t:.1f}s | "
              f"{n / train_t:.0f} samples/s | loading = {100 * load_t / train_t:.0f}% of epoch")
        del train_dl

    table = md_table(
        ["num_workers", "loader-only, s", "train epoch, s", "samples/s", "loader / epoch, %"],
        [(w, f"{a:.1f}", f"{b:.1f}", f"{c:.0f}", f"{d:.0f}") for w, a, b, c, d in rows])

    best = min(rows, key=lambda r: r[2])
    w0 = rows[0]
    verdict = [f"Fastest epoch: num_workers={best[0]} ({best[2]:.1f}s, {best[3]:.0f} samples/s)."]
    verdict.append(f"With num_workers=0 loading alone takes {w0[4]:.0f}% of the epoch time.")
    if best[1] >= 0.9 * best[2]:
        verdict.append("Even at the best setting, loader-only time is close to the epoch time: "
                       "the input pipeline (data loading) is the bottleneck.")
    else:
        verdict.append("At the best setting loading is much faster than the epoch: "
                       "compute (forward/backward) is the bottleneck, more workers do not help.")
    text = f"Task 3: model={cfg['model']}, batch={cfg['data']['batch_size']}, device={device}\n\n{table}\n\n" \
           + "\n".join(verdict) + "\n"
    (RESULTS / "task3_workers.txt").write_text(text, encoding="utf-8")
    print("\n" + text)

    ws = [r[0] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(ws, [r[2] for r in rows], "o-", label="full train epoch")
    axes[0].plot(ws, [r[1] for r in rows], "s--", label="loader only")
    axes[0].set_xlabel("num_workers")
    axes[0].set_ylabel("seconds per epoch")
    axes[0].legend()
    axes[0].grid(True)
    axes[1].plot(ws, [r[3] for r in rows], "o-")
    axes[1].set_xlabel("num_workers")
    axes[1].set_ylabel("throughput, samples/s")
    axes[1].grid(True)
    fig.suptitle("DataLoader workers study")
    fig.tight_layout()
    fig.savefig(RESULTS / "task3_workers.png", dpi=150)


if __name__ == "__main__":
    main()