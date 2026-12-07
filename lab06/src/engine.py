
import copy
import json
import random
import time
from contextlib import nullcontext
from pathlib import Path

import mlflow
import numpy as np
import psutil
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
import yaml
from torch.utils.data import DataLoader, random_split

LAB = Path(__file__).resolve().parents[1]   # .../lab06
ROOT = LAB.parent                           # repo root (Fashion-MNIST lives in ROOT/data, like in Lab 3)
RESULTS = LAB / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------- config / seed
def load_config(path=None) -> dict:
    path = Path(path) if path else LAB / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(cfg: dict) -> torch.device:
    want = cfg.get("device", "cpu")
    if want == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(want)


def setup(cfg: dict) -> torch.device:
    set_seed(cfg["seed"])
    torch.set_num_threads(cfg["num_threads"])
    return get_device(cfg)


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def md_table(headers, rows) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- models (from Lab 3)
class AttnNet(nn.Module):
    """28x28 image -> 16 patches of 7x7 -> linear(49->64) -> 2 encoder layers -> mean pool -> linear(64->10)."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(49, 64)
        layer = nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=128, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.head = nn.Linear(64, 10)

    def forward(self, x):
        x = x.unfold(2, 7, 7).unfold(3, 7, 7)
        x = x.reshape(x.size(0), 16, 49)
        x = self.enc(self.proj(x))
        return self.head(x.mean(1))


def make_model(name: str) -> nn.Module:
    if name == "MLP":
        return nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(),
                             nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10))
    if name == "CNN":
        return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Flatten(), nn.Linear(32 * 7 * 7, 10))
    if name == "Attention":
        return AttnNet()
    raise ValueError(f"unknown model: {name}")


# ----------------------------------------------------------------------------- data
_CACHE = {}


def get_datasets(cfg: dict):
    key = (cfg["seed"], cfg["data"]["val_size"])
    if key not in _CACHE:
        tf = T.Compose([T.ToTensor(), T.Normalize((0.2860,), (0.3530,))])
        full = torchvision.datasets.FashionMNIST(ROOT / "data", train=True, download=True, transform=tf)
        test = torchvision.datasets.FashionMNIST(ROOT / "data", train=False, download=True, transform=tf)
        n_val = cfg["data"]["val_size"]
        train, val = random_split(full, [len(full) - n_val, n_val],
                                  generator=torch.Generator().manual_seed(cfg["seed"]))
        _CACHE[key] = (train, val, test)
    return _CACHE[key]


def make_loaders(cfg: dict, batch_size=None, num_workers=None):
    train, val, test = get_datasets(cfg)
    bs = batch_size or cfg["data"]["batch_size"]
    nw = cfg["data"]["num_workers"] if num_workers is None else num_workers
    train_dl = DataLoader(train, batch_size=bs, shuffle=True, num_workers=nw, persistent_workers=nw > 0)
    val_dl = DataLoader(val, batch_size=512)
    test_dl = DataLoader(test, batch_size=512)
    return train_dl, val_dl, test_dl


# ----------------------------------------------------------------------------- optimizer / scheduler
def build_optimizer(cfg: dict, model: nn.Module):
    o = cfg["train"]["optimizer"]
    name = o["name"].lower()
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=o["lr"], weight_decay=o.get("weight_decay", 0.0))
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=o["lr"], momentum=o.get("momentum", 0.9),
                               weight_decay=o.get("weight_decay", 0.0))
    raise ValueError(f"unknown optimizer: {name}")


def build_scheduler(cfg: dict, opt):
    s = cfg["train"]["scheduler"]
    name = str(s["name"]).lower()
    if name in ("none", ""):
        return None
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(opt, step_size=s["step_size"], gamma=s["gamma"])
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["train"]["epochs"])
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=s["factor"],
                                                          patience=s["patience"])
    raise ValueError(f"unknown scheduler: {name}")


# ----------------------------------------------------------------------------- memory tracking
class MemTracker:
    """Peak memory: CUDA allocated memory on GPU, sampled process RSS on CPU."""

    def __init__(self, device: torch.device):
        self.cuda = device.type == "cuda"
        self.proc = psutil.Process()
        self.reset()

    def _rss(self) -> float:
        return self.proc.memory_info().rss / 2 ** 20

    def reset(self) -> None:
        self.base = self.peak = self._rss()
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()

    def sample(self) -> None:
        self.peak = max(self.peak, self._rss())

    def peak_mb(self) -> float:
        return torch.cuda.max_memory_allocated() / 2 ** 20 if self.cuda else self.peak

    def delta_mb(self) -> float:
        return self.peak_mb() if self.cuda else self.peak - self.base


# ----------------------------------------------------------------------------- train / eval
@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    total, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        total += loss_fn(out, y).item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        n += x.size(0)
    return total / n, correct / n


def train_one_epoch(model, loader, opt, loss_fn, device, accum_steps=1, mem=None):
    """One epoch with optional gradient accumulation. Returns mean train loss."""
    model.train()
    total, n = 0.0, 0
    n_batches = len(loader)
    opt.zero_grad(set_to_none=True)
    for i, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        loss = loss_fn(model(x), y)
        (loss / accum_steps).backward()
        if (i + 1) % accum_steps == 0 or (i + 1) == n_batches:
            opt.step()
            opt.zero_grad(set_to_none=True)
        total += loss.item() * x.size(0)
        n += x.size(0)
        if mem is not None and i % 10 == 0:
            mem.sample()
    return total / n


# ----------------------------------------------------------------------------- checkpoints
def get_rng_state() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}


def set_rng_state(s: dict) -> None:
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"].cpu())


def save_checkpoint(path, model, opt, sched, epoch, history, best_val_acc, cfg) -> None:
    torch.save({
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict() if sched is not None else None,
        "epoch": epoch,
        "history": history,
        "best_val_acc": best_val_acc,
        "rng": get_rng_state(),
        "config": cfg,
    }, path)


# ----------------------------------------------------------------------------- full run
def run_training(cfg, run_name, resume_from=None, stop_after=None, log_mlflow=True, verbose=True):
    """Train according to cfg. Logs params, metrics and artifacts to MLflow and saves checkpoints.

    resume_from: path to last.pt to continue from.
    stop_after:  stop (simulated interruption) after this epoch.
    """
    cfg = copy.deepcopy(cfg)
    device = setup(cfg)
    train_dl, val_dl, test_dl = make_loaders(cfg)
    model = make_model(cfg["model"]).to(device)
    opt = build_optimizer(cfg, model)
    sched = build_scheduler(cfg, opt)
    loss_fn = nn.CrossEntropyLoss()
    mem = MemTracker(device)
    epochs = cfg["train"]["epochs"]
    accum = cfg["train"]["accum_steps"]
    n_train = len(train_dl.dataset)
    is_plateau = str(cfg["train"]["scheduler"]["name"]).lower() == "plateau"

    run_dir = LAB / cfg["checkpoint"]["dir"] / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    history, start_epoch, best_acc = [], 0, 0.0
    if resume_from:
        # weights_only=False: the checkpoint also stores optimizer/scheduler/RNG state and history
        ck = torch.load(resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if sched is not None and ck["scheduler"] is not None:
            sched.load_state_dict(ck["scheduler"])
        set_rng_state(ck["rng"])
        history, start_epoch, best_acc = ck["history"], ck["epoch"], ck["best_val_acc"]
        if verbose:
            print(f"[{run_name}] resumed from {resume_from} after epoch {start_epoch}")

    if log_mlflow:
        mlflow.set_tracking_uri((LAB / cfg["mlflow"]["tracking_dir"]).as_uri())
        mlflow.set_experiment(cfg["experiment_name"])
        ctx = mlflow.start_run(run_name=run_name)
    else:
        ctx = nullcontext()

    last_epoch = start_epoch
    with ctx:
        if log_mlflow:
            params = flatten(cfg)
            params["run_name"] = run_name
            params["resumed_from"] = str(resume_from) if resume_from else "none"
            mlflow.log_params(params)

        for epoch in range(start_epoch + 1, epochs + 1):
            lr = opt.param_groups[0]["lr"]
            mem.reset()
            t0 = time.perf_counter()
            train_loss = train_one_epoch(model, train_dl, opt, loss_fn, device, accum, mem)
            train_time = time.perf_counter() - t0
            val_loss, val_acc = evaluate(model, val_dl, loss_fn, device)
            if sched is not None:
                sched.step(val_loss) if is_plateau else sched.step()

            row = dict(epoch=epoch, lr=lr, train_loss=train_loss, val_loss=val_loss, val_acc=val_acc,
                       epoch_time_s=train_time, samples_per_s=n_train / train_time,
                       peak_mem_mb=mem.peak_mb(), mem_delta_mb=mem.delta_mb())
            history.append(row)
            if log_mlflow:
                mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
            if verbose:
                print(f"[{run_name}] epoch {epoch}/{epochs}  lr={lr:.5f}  train_loss={train_loss:.4f}  "
                      f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  {n_train / train_time:.0f} samples/s")

            if val_acc > best_acc:
                best_acc = val_acc
                save_checkpoint(run_dir / "best.pt", model, opt, sched, epoch, history, best_acc, cfg)
            stopping = stop_after is not None and epoch >= stop_after
            if epoch % cfg["checkpoint"]["save_every"] == 0 or epoch == epochs or stopping:
                save_checkpoint(run_dir / "last.pt", model, opt, sched, epoch, history, best_acc, cfg)
            last_epoch = epoch
            if stopping:
                if verbose:
                    print(f"[{run_name}] interrupted after epoch {epoch}")
                break

        finished = last_epoch >= epochs
        test_loss = test_acc = None
        if finished:
            test_loss, test_acc = evaluate(model, test_dl, loss_fn, device)
            if verbose:
                print(f"[{run_name}] TEST acc = {test_acc:.4f}")
            if log_mlflow:
                mlflow.log_metrics({"test_loss": test_loss, "test_acc": test_acc})

        (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if log_mlflow:
            for name in ("config.yaml", "history.json", "last.pt", "best.pt"):
                if (run_dir / name).exists():
                    mlflow.log_artifact(str(run_dir / name))

    return dict(history=history, run_dir=run_dir, finished=finished, test_acc=test_acc, test_loss=test_loss)