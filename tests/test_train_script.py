"""Tests for the resume settings and best.pt copy in scripts/09_train.py (no GPU needed)."""

import importlib.util
from pathlib import Path

import pytest

import murk

CFG = murk.load_config()
_spec = importlib.util.spec_from_file_location(
    "train_script", murk.PROJECT_ROOT / "scripts" / "09_train.py")
train_script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(train_script)


def test_resume_uses_configured_workers() -> None:
    kw = train_script.resume_kwargs(CFG)
    assert kw["resume"] is True
    assert kw["workers"] == CFG["train"]["workers"] == 2
    assert kw["device"] == CFG["train"]["device"]
    assert kw["data"].endswith("brackish.yaml")


def test_resume_passes_only_keys_ultralytics_accepts() -> None:
    from ultralytics.engine import trainer

    src = Path(trainer.__file__).read_text(encoding="utf-8")
    for key in train_script.RESUME_KEYS:
        assert f'"{key}"' in src.split("allowed = {", 1)[1].split("}", 1)[0]


def test_copy_best(tmp_path: Path) -> None:
    best = tmp_path / "run" / "weights" / "best.pt"
    best.parent.mkdir(parents=True)
    best.write_bytes(b"weights")
    target = train_script.copy_best(best, tmp_path / "weights")
    assert target == tmp_path / "weights" / "best.pt"
    assert target.read_bytes() == b"weights"


def test_copy_best_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        train_script.copy_best(tmp_path / "nope.pt", tmp_path / "weights")
