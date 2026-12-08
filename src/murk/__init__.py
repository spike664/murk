"""Murk: stress-testing an underwater object detector with simulated murk and blur."""

from pathlib import Path

import yaml

__version__ = "0.1.0"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    """Load a YAML config file and return it as a dict."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
