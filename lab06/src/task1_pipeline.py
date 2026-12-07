import argparse

from engine import load_config, run_training


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None, help="path to YAML config (default: lab06/config.yaml)")
    p.add_argument("--run-name", default=None)
    p.add_argument("--resume", default=None, help="path to a last.pt checkpoint to continue from")
    p.add_argument("--stop-after", type=int, default=None, help="stop after this epoch")
    a = p.parse_args()

    cfg = load_config(a.config)
    name = a.run_name or f"task1_{cfg['model'].lower()}"
    out = run_training(cfg, name, resume_from=a.resume, stop_after=a.stop_after)

    print(f"\nrun: {name}  final val_acc: {out['history'][-1]['val_acc']:.4f}  test_acc: {out['test_acc']}")
    print(f"checkpoints: {out['run_dir']}")
    print("MLflow UI: mlflow ui --backend-store-uri ./mlruns   (run it from the lab06 folder)")


if __name__ == "__main__":
    main()