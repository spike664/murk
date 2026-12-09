"""Shared figure style: palette, text inks, saving, dataset credit.

Colours follow a validated categorical order (first three slots are colour-blind safe in
every pairing): fish, crab, starfish keep the same hue in every figure. Pooled results and
classes without enough data are grey. Blur levels use one blue ramp, light (no blur) to dark.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
CLASS_COLOURS = {"fish": "#257de0", "crab": "#f47230", "starfish": "#00b894"}
OTHER = "#8c8c8c"
BLUE_RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]  # ordinal, >= step 250
SEQ_BLUES = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac",
             "#0e3d7e"]
CREDIT = ("Images: Brackish Dataset (Pedersen et al., CVPRW 2019), CC BY-SA 4.0; "
          "degraded and annotated for Murk. This image is shared under CC BY-SA 4.0.")
S_LABEL = "murk strength s (simulator units)"
SIGMA_LABEL = "blur sigma (px at 1920x1080)"


def colour(cls: str) -> str:
    return CLASS_COLOURS.get(cls, OTHER)


def blur_colours(n: int) -> list[str]:
    """n ordinal blues from light to dark."""
    if n > len(BLUE_RAMP):
        raise ValueError("too many blur levels for the ramp")
    idx = [round(i * (len(BLUE_RAMP) - 1) / max(n - 1, 1)) for i in range(n)]
    return [BLUE_RAMP[i] for i in idx]


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "axes.titlecolor": TEXT,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
        "legend.frameon": False, "lines.linewidth": 2,
    })


def save(fig, path: Path, dpi: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path
