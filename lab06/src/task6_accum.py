import copy

import matplotlib

from engine import RESULTS, load_config, md_table, run_training

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EPOCHS = 5
RUNS = [("bs256_acc1", 256, 1), ("bs64_acc4", 64, 4)]


def main() -> None:
    base = load_config()
    base["train"]["epochs"] = EPOCHS
    base["train"]["scheduler"]["name"] = "none"

    results = {}
    for name, bs, acc in RUNS:
        cfg = copy.deepcopy(base)
        cfg["data"]["batch_size"] = bs
        cfg["train"]["accum_steps"] = acc
        results[name] = run_training(cfg, f"task6_{name}")

    rows = []
    for name, bs, acc in RUNS:
        o = results[name]
        h = o["history"]
        rows.append((name, bs, acc, bs * acc, f"{h[-1]['train_loss']:.4f}",
                     f"{h[-1]['val_acc']:.4f}", f"{o['test_acc']:.4f}"))
    table = md_table(["run", "batch", "accumulation", "effective batch", "final train loss",
                      "final val acc", "test acc"], rows)

    ref, emu = results["bs256_acc1"]["history"], results["bs64_acc4"]["history"]
    max_dacc = max(abs(a["val_acc"] - b["val_acc"]) for a, b in zip(ref, emu))
    max_dloss = max(abs(a["train_loss"] - b["train_loss"]) for a, b in zip(ref, emu))
    verdict = (f"bs256 vs bs64x4: max |val acc difference| over epochs = {max_dacc:.4f}, "
               f"max |train loss difference| = {max_dloss:.4f}. Small differences are expected: the batches "
               f"contain different samples, but each gradient step uses the same effective batch size.")
    text = f"Task 6: model={base['model']}, {EPOCHS} epochs\n\n{table}\n\n{verdict}\n"
    (RESULTS / "task6_accum.txt").write_text(text, encoding="utf-8")
    print("\n" + text)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, _, _ in RUNS:
        h = results[name]["history"]
        ep = [r["epoch"] for r in h]
        axes[0].plot(ep, [r["train_loss"] for r in h], "o-", label=name)
        axes[1].plot(ep, [r["val_acc"] for r in h], "o-", label=name)
    axes[0].set_ylabel("train loss")
    axes[1].set_ylabel("val accuracy")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(True)
    axes[0].legend()
    fig.suptitle("Gradient accumulation: batch 64 x 4 vs batch 256")
    fig.tight_layout()
    fig.savefig(RESULTS / "task6_accum.png", dpi=150)


if __name__ == "__main__":
    main()