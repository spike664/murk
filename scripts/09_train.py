"""Phase 4: train YOLO11n on the train split, validating on val (never test).

Usage:
  python scripts/09_train.py --smoke         # 1 epoch on a tiny subset; prints timing
  python scripts/09_train.py                 # full run; copies best.pt to weights/best.pt
  python scripts/09_train.py --resume        # continue the full run from its last.pt
  python scripts/09_train.py --check-resume  # show the settings a resume would use, then stop
                                             # before the first epoch (no training happens)
"""

from __future__ import annotations

import argparse
import random
import shutil
import time
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

import murk

# Settings Ultralytics lets a resumed run change; everything else comes from the checkpoint.
RESUME_KEYS = ("workers", "device")


class _StopBeforeTraining(Exception):
    """Raised by the --check-resume callback once the trainer is fully set up."""


def make_smoke_dataset(cfg: dict) -> str:
    """Write a dataset yaml over a seeded random subset of the train and val splits."""
    proc = murk.PROJECT_ROOT / cfg["paths"]["processed"]
    sc = cfg["train"]["smoke"]
    rng = random.Random(cfg["seed"])
    out = proc / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    for split, n in (("train", sc["train_images"]), ("val", sc["val_images"])):
        paths = (proc / "splits" / f"{split}.txt").read_text().split()
        (out / f"{split}.txt").write_text("\n".join(rng.sample(paths, n)) + "\n", encoding="utf-8")
    full = yaml.safe_load((proc / "brackish.yaml").read_text())
    smoke = {"path": str(out.resolve()), "train": "train.txt", "val": "val.txt",
             "names": full["names"]}
    yml = out / "smoke.yaml"
    yml.write_text(yaml.safe_dump(smoke, sort_keys=False), encoding="utf-8")
    return str(yml)


def full_run_dir(cfg: dict) -> Path:
    """Ultralytics output folder of the full training run."""
    return murk.PROJECT_ROOT / cfg["train"]["project"] / cfg["train"]["name"]


def resume_kwargs(cfg: dict) -> dict:
    """Arguments for model.train() when resuming the full run from its last.pt."""
    tc = cfg["train"]
    return {
        "resume": True,
        "data": str(murk.PROJECT_ROOT / cfg["paths"]["processed"] / "brackish.yaml"),
        **{k: tc[k] for k in RESUME_KEYS},
    }


def copy_best(best: Path, weights_dir: Path) -> Path:
    """Copy a run's best.pt to weights_dir/best.pt and return the target path."""
    if not best.exists():
        raise FileNotFoundError(f"no best.pt at {best}")
    weights_dir.mkdir(parents=True, exist_ok=True)
    target = weights_dir / "best.pt"
    shutil.copy2(best, target)
    return target


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="1-epoch run on a tiny subset")
    mode.add_argument("--resume", action="store_true", help="continue the full run from last.pt")
    mode.add_argument("--check-resume", action="store_true",
                      help="print the settings a resume would use and stop before training")
    args = ap.parse_args()
    cfg = murk.load_config()
    tc = cfg["train"]
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not available; see README Phase 4 for the Colab route")
    print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__}")
    weights_dir = murk.PROJECT_ROOT / cfg["paths"]["weights"]
    weights_dir.mkdir(parents=True, exist_ok=True)

    if args.resume or args.check_resume:
        last = full_run_dir(cfg) / "weights" / "last.pt"
        if not last.exists():
            raise SystemExit(f"nothing to resume: {last} does not exist")
        model = YOLO(str(last))
        kwargs = resume_kwargs(cfg)
        if args.check_resume:
            def report(trainer) -> None:
                print("Effective settings after resume set-up:")
                print(f"  workers     = {trainer.args.workers}")
                print(f"  train loader workers actually built = {trainer.train_loader.num_workers}")
                print(f"  device      = {trainer.args.device}")
                print(f"  epochs      = {trainer.epochs} (from checkpoint)")
                print(f"  start epoch = {trainer.start_epoch + 1} (1-based)")
                print(f"  patience    = {trainer.args.patience}, batch = {trainer.args.batch}, "
                      f"imgsz = {trainer.args.imgsz}, seed = {trainer.args.seed}")
                print(f"  data        = {trainer.args.data}")
                print(f"  save_dir    = {trainer.save_dir}")
                print(f"  best.pt     = {trainer.best} -> copied to {weights_dir / 'best.pt'}")
                raise _StopBeforeTraining
            model.add_callback("on_pretrain_routine_end", report)
            try:
                model.train(**kwargs)
            except _StopBeforeTraining:
                print("Stopped before the first training step (check only; nothing trained).")
            return
    elif args.smoke:
        model = YOLO(str(weights_dir / tc["model"]) if (weights_dir / tc["model"]).exists()
                     else tc["model"])
        kwargs = {"data": make_smoke_dataset(cfg), "epochs": tc["smoke"]["epochs"],
                  "name": tc["smoke"]["name"], "plots": False}
    else:
        model = YOLO(str(weights_dir / tc["model"]) if (weights_dir / tc["model"]).exists()
                     else tc["model"])
        kwargs = {"data": str(murk.PROJECT_ROOT / cfg["paths"]["processed"] / "brackish.yaml"),
                  "epochs": tc["epochs"], "name": tc["name"], "plots": True}

    if not (args.resume or args.check_resume):
        kwargs.update(imgsz=tc["imgsz"], batch=tc["batch"], workers=tc["workers"],
                      device=tc["device"], seed=cfg["seed"], deterministic=tc["deterministic"],
                      patience=tc["patience"], project=str(murk.PROJECT_ROOT / tc["project"]),
                      exist_ok=True)
    start = time.perf_counter()
    model.train(**kwargs)
    print(f"Training wall time this session: {time.perf_counter() - start:.1f} s")
    best = Path(model.trainer.best)
    if args.smoke:
        print(f"Smoke run weights: {best} (exists: {best.exists()})")
    else:
        print(f"Copied {best} -> {copy_best(best, weights_dir)}")


if __name__ == "__main__":
    main()
