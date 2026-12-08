"""Phase 1 smoke tests: the package and its key dependencies import, and the config loads."""

import importlib

import pytest

import murk

MODULES = ["data", "degrade", "detect", "search", "analyze", "plot"]
DEPENDENCIES = ["numpy", "cv2", "pandas", "yaml", "matplotlib", "tqdm", "ultralytics", "torch"]


@pytest.mark.parametrize("name", MODULES)
def test_murk_modules_import(name: str) -> None:
    importlib.import_module(f"murk.{name}")


@pytest.mark.parametrize("name", DEPENDENCIES)
def test_dependencies_import(name: str) -> None:
    importlib.import_module(name)


def test_default_config_loads() -> None:
    cfg = murk.load_config()
    assert isinstance(cfg["seed"], int)
    assert "paths" in cfg
