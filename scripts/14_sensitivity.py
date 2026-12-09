"""Phase 5.4: compare each sensitivity run with the main run (same frames).

For conf015 / conf040 (raw s is comparable):
  A. clean detection per class (boxes, animals = tracks, videos) and the reporting rule;
  B. ALL objects each run finds clean: median loss s per class and blur level;
  C. objects found clean in BOTH runs: median loss s, how many are lost earlier / about the
     same / later, and Spearman rank correlation.
For equal_k (s no longer means the same degradation): only patterns are compared -
  rank correlation on shared objects, the order of classes by median loss s, and a check that
  lost_at_zero is unchanged (at s = 0 the murk model does nothing, so it must be identical).

Loss s: break -> s_break, lost_at_zero -> 0, survives_max -> above s_max. Medians use all objects.
Classes reported are those meeting the reporting rule in the MAIN run; pooled rows are marked
as dominated by small_fish.

Writes results/sensitivity.md.
Usage: python scripts/14_sensitivity.py
"""

from __future__ import annotations

import collections

import numpy as np

import murk
from murk.analyze import class_eligibility, loss_s, median_loss_s, paired_shift, spearman
from murk.pipeline import read_csv

POOLED = "all classes (pooled; dominated by small_fish)"


def obj_key(r: dict) -> tuple:
    return (r["frame"], r["object_id"], r["x1"])


def load_run(d) -> tuple[dict, list[dict]]:
    """{(object key, sigma): loss s} and the clean_objects rows of one run."""
    loss = {(obj_key(r), float(r["sigma"])): loss_s(r["outcome"], r["s_break"] or None)
            for r in read_csv(d / "breaking_points.csv")}
    return loss, read_csv(d / "clean_objects.csv")


def counts_of(objs, classes, rc):
    found = [(o["cls"], o["video"], int(o["object_id"])) for o in objs if int(o["clean_found"])]
    return class_eligibility(found, classes, rc["min_found_objects"], rc["min_videos"])


def main() -> None:
    cfg = murk.load_config()
    root = murk.PROJECT_ROOT
    res = root / cfg["paths"]["results"]
    classes, rc = cfg["data"]["class_names"], cfg["report"]
    s_max = cfg["degrade"]["s_max"]
    sigmas = [float(s) for s in cfg["search"]["blur_levels"]]
    tol = cfg["search"]["agreement"]["max_s_diff"]
    main_loss, main_objs = load_run(res)
    cls_of = {obj_key(o): o["cls"] for o in main_objs}
    vid_of = {obj_key(o): o["video"] for o in main_objs}
    main_counts = counts_of(main_objs, classes, rc)
    reported = [c for c in classes if main_counts[c].eligible]
    groups = [(c, {c}) for c in reported] + [(POOLED, set(classes))]

    md = ["# Phase 5.4: sensitivity of breaking points", "",
          f"Each setting reruns the main search on the same {len({o['frame'] for o in main_objs})}"
          " frames with one thing changed. Loss s = murk strength at which an object is lost "
          f"(lost_at_zero = 0, survives_max = above {s_max:g}); medians over all objects. "
          f"'About the same' = within {tol} in s (search precision, 5.2). Classes shown: those "
          f"meeting the reporting rule in the main run ({', '.join(reported)}); the pooled row "
          "is dominated by small_fish (most objects).", ""]
    for name, setting in cfg["sensitivity"]["settings"].items():
        d = res / "sensitivity" / name
        if not (d / "breaking_points.csv").exists():
            md += [f"## {name}", "", "Not run yet.", ""]
            continue
        loss, objs = load_run(d)
        if {o["frame"] for o in objs} != {o["frame"] for o in main_objs}:
            raise SystemExit(f"{name}: frames differ from the main run")
        cnt = counts_of(objs, classes, rc)
        raw_ok = "k_rgb" not in setting
        md += [f"## {name}: {setting}", "",
               "### A. Clean detection (boxes / animals / videos) and reporting rule", "",
               "| class | main | this setting | rule met (main -> setting) |", "|---|---|---|---|"]
        for c in classes:
            m, s = main_counts[c], cnt[c]
            md.append(f"| {c} | {m.boxes} / {m.tracks} / {m.videos} | {s.boxes} / {s.tracks} / "
                      f"{s.videos} | {'yes' if m.eligible else 'no'} -> "
                      f"{'yes' if s.eligible else 'no'} |")
        both = {k for k in main_loss if k in loss}
        md += ["", f"Objects found clean in both runs: {len({k[0] for k in both})} "
               f"(main {len({k[0] for k in main_loss})}, "
               f"this setting {len({k[0] for k in loss})}).",
               ""]
        if raw_ok:
            md += ["### B. All objects each run finds clean: median loss s", "",
                   "| group | sigma | main: n, median | setting: n, median |",
                   "|---|---:|---|---|"]
            for g, cs in groups:
                for sg in sigmas:
                    a = [v for (k, s), v in main_loss.items() if s == sg and cls_of[k] in cs]
                    b = [v for (k, s), v in loss.items() if s == sg and cls_of[k] in cs]
                    md.append(f"| {g} | {sg:g} | {len(a)}, {median_loss_s(a, s_max)} | "
                              f"{len(b)}, {median_loss_s(b, s_max)} |")
            md += ["", "### C. Objects found clean in both runs", "",
                   "| group | animals | videos | sigma | n | median main | median setting | "
                   "lost earlier / same / later | Spearman |",
                   "|---|---:|---:|---:|---:|---|---|---|---:|"]
        else:
            md += ["### C. Objects found clean in both runs (patterns only; raw s not comparable)",
                   "", "| group | animals | videos | sigma | n | "
                   "Spearman (rank agreement of loss s) |",
                   "|---|---:|---:|---:|---:|---:|"]
        for g, cs in groups:
            keys_g = [k for k in both if cls_of[k[0]] in cs]
            animals = len({(vid_of[k[0]], k[0][1]) for k in keys_g})
            videos = len({vid_of[k[0]] for k in keys_g})
            for sg in sigmas:
                ks = sorted(k for k in keys_g if k[1] == sg)
                a, b = [main_loss[k] for k in ks], [loss[k] for k in ks]
                rho = spearman(a, b)
                rho_s = "-" if np.isnan(rho) else f"{rho:.2f}"
                if raw_ok:
                    e, s_, la = paired_shift(a, b, tol)
                    md.append(f"| {g} | {animals} | {videos} | {sg:g} | {len(ks)} | "
                              f"{median_loss_s(a, s_max)} | {median_loss_s(b, s_max)} | "
                              f"{e} / {s_} / {la} | {rho_s} |")
                else:
                    md.append(f"| {g} | {animals} | {videos} | {sg:g} | {len(ks)} | {rho_s} |")
        if not raw_ok:
            md += ["", "### Order of classes by pooled median loss s (highest first)", "",
                   "Pooled medians only; the videos of each class disagree, so this order "
                   "does not hold for every video (see `results/analysis.md`).", "",
                   "| sigma | main | equal k_c |", "|---:|---|---|"]
            for sg in sigmas:
                orders = []
                for run in (main_loss, loss):
                    meds = {c: [v for (k, s), v in run.items() if s == sg and cls_of[k] == c]
                            for c in reported}
                    orders.append(" > ".join(f"{c} ({median_loss_s(v, s_max)})" for c, v in
                                             sorted(meds.items(),
                                                    key=lambda kv: -np.median(kv[1]))))
                md.append(f"| {sg:g} | {orders[0]} | {orders[1]} |")
            lz = collections.Counter()
            for k in both:
                lz["same"] += (main_loss[k] == 0) == (loss[k] == 0)
                lz["n"] += 1
            md += ["", f"Check: lost_at_zero agrees for {lz['same']} of {lz['n']} shared "
                   "(object, blur) pairs (expected: all, since s = 0 adds no murk)."]
        md.append("")
    (res / "sensitivity.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
