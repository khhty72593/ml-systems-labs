import torch.nn as nn
from torch.profiler import ProfilerActivity, profile, record_function

from engine import RESULTS, build_optimizer, load_config, make_loaders, make_model, md_table, setup

PHASES = ["data_loading", "forward", "backward", "optimizer_step"]


def main() -> None:
    cfg = load_config()
    device = setup(cfg)
    model = make_model(cfg["model"]).to(device)
    opt = build_optimizer(cfg, model)
    loss_fn = nn.CrossEntropyLoss()
    train_dl, _, _ = make_loaders(cfg)

    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
    model.train()
    it = iter(train_dl)
    with profile(activities=activities) as prof:
        for _ in range(len(train_dl)):
            with record_function("data_loading"):
                x, y = next(it)
                x, y = x.to(device), y.to(device)
            with record_function("forward"):
                loss = loss_fn(model(x), y)
            with record_function("backward"):
                loss.backward()
            with record_function("optimizer_step"):
                opt.step()
                opt.zero_grad(set_to_none=True)

    avg = {e.key: e for e in prof.key_averages()}
    ms = {p: (avg[p].cpu_time_total / 1000 if p in avg else 0.0) for p in PHASES}
    total = sum(ms.values()) or 1.0
    table = md_table(["phase", "time, ms", "share, %"],
                     [(p, f"{ms[p]:.0f}", f"{100 * ms[p] / total:.1f}") for p in PHASES])

    text = (f"Task 2: one profiled epoch, model={cfg['model']}, batch={cfg['data']['batch_size']}, "
            f"num_workers={cfg['data']['num_workers']}, device={device}\n\n{table}\n")
    (RESULTS / "task2_profile.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()