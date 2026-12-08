"""Phase 4.5: evaluate the trained detector ONCE on the test split.

Writes results/clean_metrics.csv (precision, recall, mAP50, mAP50-95 per class and overall).
Refuses to run again if that file already exists, so the test set is evaluated only once.

Usage: python scripts/11_eval_test.py
"""

from __future__ import annotations

import csv
import sys

from ultralytics import YOLO

import murk


def main() -> None:
    cfg = murk.load_config()
    root = murk.PROJECT_ROOT
    out = root / cfg["paths"]["results"] / "clean_metrics.csv"
    if out.exists():
        sys.exit(f"{out} already exists: the test set has been evaluated once already. Not rerun.")
    tc, mc = cfg["train"], cfg["match"]
    model = YOLO(str(root / cfg["paths"]["weights"] / "best.pt"))
    m = model.val(data=str(root / cfg["paths"]["processed"] / "brackish.yaml"), split="test",
                  imgsz=tc["imgsz"], batch=tc["batch"], device=tc["device"], workers=tc["workers"],
                  plots=False, save_json=False, project=str(root / tc["project"]),
                  name="test_eval", exist_ok=True)
    names = cfg["data"]["class_names"]
    nt = m.nt_per_class  # labelled instances per class in test
    rows = [{"class": "all", "instances": int(nt.sum()),
             "precision": m.box.mp, "recall": m.box.mr, "mAP50": m.box.map50,
             "mAP50_95": m.box.map}]
    for i, name in enumerate(names):
        if nt[i] == 0:
            rows.append({"class": name, "instances": 0, "precision": "", "recall": "",
                         "mAP50": "", "mAP50_95": ""})
            continue
        p, r, ap50, ap = m.box.class_result(list(m.box.ap_class_index).index(i))
        rows.append({"class": name, "instances": int(nt[i]), "precision": p, "recall": r,
                     "mAP50": ap50, "mAP50_95": ap})
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in row.items()})
    print(f"wrote {out} (conf for mAP: Ultralytics default 0.001; hit-rule conf {mc['conf']} "
          "is used only in Phase 5)")
    print(out.read_text())


if __name__ == "__main__":
    main()
