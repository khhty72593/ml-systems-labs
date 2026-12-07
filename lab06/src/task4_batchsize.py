import copy
import statistics

from engine import RESULTS, load_config, md_table, run_training

BATCH_SIZES = [32, 64, 128, 256, 512]
EPOCHS = 5


def main() -> None:
    base = load_config()
    base["train"]["epochs"] = EPOCHS
    base["train"]["accum_steps"] = 1
    base["train"]["scheduler"]["name"] = "none"

    rows = []
    for bs in BATCH_SIZES:
        cfg = copy.deepcopy(base)
        cfg["data"]["batch_size"] = bs
        out = run_training(cfg, f"task4_bs{bs}")
        h = out["history"]
        rows.append((bs,
                     f"{statistics.mean(r['samples_per_s'] for r in h):.0f}",
                     f"{max(r['peak_mem_mb'] for r in h):.0f}",
                     f"{h[-1]['val_acc']:.4f}",
                     f"{out['test_acc']:.4f}"))

    table = md_table(["batch size", "throughput, samples/s", "peak memory, MB",
                      "val acc (epoch 5)", "test acc"], rows)
    note = ("Peak memory on CPU is the largest resident set size (RSS) of the process, "
            "so it includes Python and PyTorch overhead.")
    text = (f"Task 4: model={base['model']}, {EPOCHS} epochs, "
            f"optimizer={base['train']['optimizer']['name']}\n\n{table}\n\n{note}\n")
    (RESULTS / "task4_batch.txt").write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()