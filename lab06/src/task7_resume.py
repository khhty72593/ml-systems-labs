import copy

import matplotlib

from engine import RESULTS, load_config, md_table, run_training

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EPOCHS = 6
INTERRUPT_AT = 3


def main() -> None:
    cfg = load_config()
    cfg["train"]["epochs"] = EPOCHS
    cfg["train"]["accum_steps"] = 1
    cfg["train"]["scheduler"]["name"] = "cosine"

    full = run_training(copy.deepcopy(cfg), "task7_full")
    part = run_training(copy.deepcopy(cfg), "task7_part1", stop_after=INTERRUPT_AT)
    ckpt = part["run_dir"] / "last.pt"
    resumed = run_training(copy.deepcopy(cfg), "task7_resumed", resume_from=ckpt)

    hf, hr = full["history"], resumed["history"]
    rows = [(a["epoch"], f"{a['train_loss']:.4f}", f"{b['train_loss']:.4f}",
             f"{a['val_acc']:.4f}", f"{b['val_acc']:.4f}",
             f"{abs(a['val_acc'] - b['val_acc']):.4f}") for a, b in zip(hf, hr)]
    table = md_table(["epoch", "train loss (full)", "train loss (resumed)",
                      "val acc (full)", "val acc (resumed)", "|val acc diff|"], rows)
    max_dloss = max(abs(a["train_loss"] - b["train_loss"]) for a, b in zip(hf, hr))
    max_dacc = max(abs(a["val_acc"] - b["val_acc"]) for a, b in zip(hf, hr))
    verdict = (f"Interrupted after epoch {INTERRUPT_AT}, resumed from {ckpt.name}. "
               f"Max |train loss diff| = {max_dloss:.6f}, max |val acc diff| = {max_dacc:.6f}. "
               f"Test acc: full = {full['test_acc']:.4f}, resumed = {resumed['test_acc']:.4f}.")
    text = f"Task 7: model={cfg['model']}, {EPOCHS} epochs, cosine scheduler\n\n{table}\n\n{verdict}\n"
    (RESULTS / "task7_resume.txt").write_text(text, encoding="utf-8")
    print("\n" + text)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, label in zip(axes, ("train_loss", "val_acc"), ("train loss", "val accuracy")):
        ax.plot([r["epoch"] for r in hf], [r[key] for r in hf], "o-", label="uninterrupted")
        ax.plot([r["epoch"] for r in hr], [r[key] for r in hr], "x--", label="interrupted + resumed")
        ax.axvline(INTERRUPT_AT, color="gray", linestyle=":", label=f"interrupt (epoch {INTERRUPT_AT})")
        ax.set_xlabel("epoch")
        ax.set_ylabel(label)
        ax.grid(True)
    axes[0].legend()
    fig.suptitle("Resume from checkpoint")
    fig.tight_layout()
    fig.savefig(RESULTS / "task7_resume.png", dpi=150)


if __name__ == "__main__":
    main()