import copy

import matplotlib

from engine import RESULTS, load_config, md_table, run_training

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EPOCHS = 10
ADAM = dict(name="adam", lr=0.001, momentum=0.9, weight_decay=0.0)
SGD = dict(name="sgd", lr=0.05, momentum=0.9, weight_decay=0.0)

RUNS = [  # (run name, optimizer, scheduler)
    ("adam_step", ADAM, "step"),
    ("adam_cosine", ADAM, "cosine"),
    ("adam_plateau", ADAM, "plateau"),
    ("sgd_cosine", SGD, "cosine"),
]


def main() -> None:
    base = load_config()
    base["train"]["epochs"] = EPOCHS
    base["train"]["accum_steps"] = 1
    base["train"]["scheduler"].update(step_size=3, gamma=0.5, factor=0.5, patience=1)

    results = {}
    for name, opt_cfg, sched in RUNS:
        cfg = copy.deepcopy(base)
        cfg["train"]["optimizer"] = dict(opt_cfg)
        cfg["train"]["scheduler"]["name"] = sched
        results[name] = run_training(cfg, f"task5_{name}")

    rows = []
    for name, opt_cfg, sched in RUNS:
        o = results[name]
        h = o["history"]
        rows.append((name, opt_cfg["name"], sched, f"{h[-1]['train_loss']:.4f}",
                     f"{h[-1]['val_acc']:.4f}", f"{max(r['val_acc'] for r in h):.4f}",
                     f"{o['test_acc']:.4f}", f"{h[-1]['lr']:.5f}"))
    table = md_table(["run", "optimizer", "scheduler", "final train loss", "final val acc",
                      "best val acc", "test acc", "lr in last epoch"], rows)
    text = (f"Task 5: model={base['model']}, {EPOCHS} epochs per run, batch={base['data']['batch_size']}\n"
            f"Adam lr={ADAM['lr']}, SGD lr={SGD['lr']} momentum={SGD['momentum']}\n\n{table}\n")
    (RESULTS / "task5_sched.txt").write_text(text, encoding="utf-8")
    print("\n" + text)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for name, _, _ in RUNS:
        h = results[name]["history"]
        ep = [r["epoch"] for r in h]
        axes[0].plot(ep, [r["val_acc"] for r in h], "o-", label=name)
        axes[1].plot(ep, [r["train_loss"] for r in h], "o-", label=name)
        axes[2].plot(ep, [r["lr"] for r in h], "o-", label=name)
    for ax, label in zip(axes, ("val accuracy", "train loss", "learning rate")):
        ax.set_xlabel("epoch")
        ax.set_ylabel(label)
        ax.grid(True)
    axes[2].set_yscale("log")
    axes[0].legend()
    fig.suptitle("Schedulers and optimizers, equal 10-epoch budget")
    fig.tight_layout()
    fig.savefig(RESULTS / "task5_sched.png", dpi=150)


if __name__ == "__main__":
    main()