"""Phase 6: breaking-point analysis and figures (main run, results/breaking_points.csv).

Rules (PROGRESS.md, Phase 6 notes):
- loss s per object and blur level: break -> s_break, lost_at_zero -> 0, survives_max -> above
  s_max (3). Medians use ALL objects, never "break" outcomes only.
- Results are shown for the classes that meet the reporting rule, each on its own; classes below
  it get counts only. Any pooled result is labelled as dominated by small_fish.
- Every class result carries its counts: boxes, animals (distinct tracks) and videos.
- 95% intervals bootstrap over VIDEOS. With 3-4 videos they are unreliable, so each video's own
  value is shown next to them.

Writes results/analysis.md, results/class_summary.csv, results/size_summary.csv and
results/figures/{failure_map,share_detected,median_loss,size_vs_class,size_thirds}.png.
Usage: python scripts/15_analysis.py
"""

from __future__ import annotations

import collections
import csv

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import murk
from murk import plot
from murk.analyze import (
    class_eligibility,
    distinct_resamples,
    loss_s,
    median_or_inf,
    share_detected,
    tertile,
    tertile_edges,
    video_bootstrap,
)
from murk.pipeline import read_csv
from murk.search import s_values

POOLED = "all classes pooled"
POOLED_NOTE = "dominated by small_fish"
THIRDS = ("smallest third", "middle third", "largest third")


def short(video: str) -> str:
    """'2019-02-20_19-18-56to...' -> '02-20 19:18'."""
    d, t = video.split("to")[0].split("_")
    return f"{d[5:]} {t[:5].replace('-', ':')}"


def fmt_s(x: float, s_max: float) -> str:
    if np.isnan(x):
        return "-"
    return f">{s_max:g}" if np.isinf(x) else f"{x:.2f}"


def load_objects(res) -> dict:
    """One entry per searched object: class, video, track, area, loss s per blur level."""
    objs: dict = {}
    for r in read_csv(res / "breaking_points.csv"):
        k = (r["frame"], r["object_id"], r["x1"])
        o = objs.setdefault(k, {"cls": r["cls"], "video": r["video"], "area": float(r["area_px"]),
                                "track": (r["video"], r["object_id"]), "loss": {}})
        o["loss"][float(r["sigma"])] = loss_s(r["outcome"], r["s_break"] or None)
    return objs


def counts(objs) -> tuple[int, int, int]:
    return len(objs), len({o["track"] for o in objs}), len({o["video"] for o in objs})


def plot_top(y: float, s_max: float) -> float:
    """Survivors (inf) are drawn just above s_max."""
    return s_max + 0.15 if np.isinf(y) else y


def main() -> None:
    cfg = murk.load_config()
    root = murk.PROJECT_ROOT
    res = root / cfg["paths"]["results"]
    ac, rc = cfg["analysis"], cfg["report"]
    figs = res / ac["figures_dir"]
    s_max = cfg["degrade"]["s_max"]
    sigmas = [float(s) for s in cfg["search"]["blur_levels"]]
    s_grid = s_values(s_max, cfg["search"]["grid_s_step"])
    classes = cfg["data"]["class_names"]
    plot.style()

    objs = load_objects(res)
    clean = read_csv(res / "clean_objects.csv")
    elig = class_eligibility([(o["cls"], o["video"], int(o["object_id"])) for o in clean
                              if int(o["clean_found"])], classes, rc["min_found_objects"],
                             rc["min_videos"])
    reported = [c for c in classes if elig[c].eligible]
    by_cls = {c: [o for o in objs.values() if o["cls"] == c] for c in classes}
    groups = [(c, by_cls[c]) for c in reported] + [(POOLED, list(objs.values()))]
    n_small = len(by_cls["small_fish"])

    def title(name, g):
        b, a, v = counts(g)
        extra = f"\n({POOLED_NOTE}: {n_small} of {b} boxes)" if name == POOLED else ""
        return f"{name}: {b} boxes, {a} animals, {v} videos{extra}"

    # ------------------------------------------------------------ per-class summary table
    rows, md_class = [], []
    seed = cfg["seed"]
    for name, g in groups:
        b, a, v = counts(g)
        md_class += [f"### {title(name, g).replace(chr(10), ' ')}", ""]
        if v < ac["few_videos"]:
            md_class += [f"**Only {v} videos:** the 95% interval resamples whole videos and can "
                         f"take only {distinct_resamples(v)} different resamples, so it is "
                         "unreliable; read it together with each video's own median.", ""]
        md_class += ["| sigma | median loss s | 95% interval (videos) | each video's median "
                     "(boxes) | lost at s=0 | still found at s=3 | "
                     f"still detected at s={ac['share_at_s']:g} |",
                     "|---:|---:|---|---|---:|---:|---:|"]
        for sg in sigmas:
            vals = [o["loss"][sg] for o in g]
            per_vid = collections.defaultdict(list)
            for o in g:
                per_vid[o["video"]].append(o["loss"][sg])
            med = median_or_inf(vals)
            lo, hi = video_bootstrap(per_vid, ac["n_boot"], seed, ac["ci"])
            vids = "; ".join(f"{short(k)}: {fmt_s(median_or_inf(x), s_max)} ({len(x)})"
                             for k, x in sorted(per_vid.items()))
            lz = float(np.mean([x == 0 for x in vals]))
            sv = float(np.mean([np.isinf(x) for x in vals]))
            det = float(share_detected(vals, [ac["share_at_s"]])[0])
            md_class.append(f"| {sg:g} | {fmt_s(med, s_max)} | {fmt_s(lo, s_max)} - "
                            f"{fmt_s(hi, s_max)} | {vids} | {lz:.0%} | {sv:.0%} | {det:.0%} |")
            rows.append({"group": name, "sigma": sg, "boxes": b, "animals": a, "videos": v,
                         "median_loss_s": fmt_s(med, s_max), "ci_low": fmt_s(lo, s_max),
                         "ci_high": fmt_s(hi, s_max), "per_video_medians": vids,
                         "share_lost_at_zero": f"{lz:.4f}", "share_survives_max": f"{sv:.4f}",
                         f"share_detected_at_s{ac['share_at_s']:g}": f"{det:.4f}",
                         "pooled_note": POOLED_NOTE if name == POOLED else ""})
        md_class.append("")
    with open(res / "class_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ------------------------------------------------------------ figure 1: failure map
    cmap = LinearSegmentedColormap.from_list("blues", plot.SEQ_BLUES)
    fig, axes = plt.subplots(len(groups), 1, figsize=(7.5, 1.7 * len(groups) + 0.6),
                             sharex=True, constrained_layout=True)
    step = s_grid[1] - s_grid[0]
    for ax, (name, g) in zip(axes, groups, strict=True):
        grid = np.array([share_detected([o["loss"][sg] for o in g], s_grid) for sg in sigmas])
        im = ax.imshow(grid, aspect="auto", origin="lower", cmap=cmap, vmin=0, vmax=1,
                       extent=(-step / 2, s_max + step / 2, -0.5, len(sigmas) - 0.5),
                       interpolation="nearest")
        ax.set_yticks(range(len(sigmas)), [f"{s:g}" for s in sigmas])
        ax.set_ylabel(plot.SIGMA_LABEL if ax is axes[len(axes) // 2] else "")
        ax.set_title(title(name, g), loc="left", fontsize=9)
        ax.grid(False)
    axes[-1].set_xlabel(plot.S_LABEL)
    cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02)
    cb.set_label("share of objects still detected")
    fig.suptitle("Failure map: share of clean-detected objects still found, by murk and blur",
                 x=0.02, ha="left", fontsize=11, fontweight="bold")
    plot.save(fig, figs / "failure_map.png", ac["dpi"])

    # ------------------------------------------------------------ figure 2: share curves
    bc = plot.blur_colours(len(sigmas))
    fig, axes = plt.subplots(1, len(groups), figsize=(3.2 * len(groups), 3.3), sharey=True,
                             constrained_layout=True)
    for ax, (name, g) in zip(axes, groups, strict=True):
        for sg, col in zip(sigmas, bc, strict=True):
            ax.plot(s_grid, share_detected([o["loss"][sg] for o in g], s_grid), color=col,
                    label=f"sigma {sg:g}")
        b, a, v = counts(g)
        ax.set_title(f"{name}\n{b} boxes, {a} animals, {v} videos"
                     + (f"\n({POOLED_NOTE})" if name == POOLED else ""), fontsize=9)
        ax.set_xlabel(plot.S_LABEL)
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("share still detected")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title=plot.SIGMA_LABEL, loc="outside lower center",
               ncol=len(sigmas), fontsize=8, title_fontsize=8)
    fig.suptitle("Share of clean-detected objects still found as murk increases",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    plot.save(fig, figs / "share_detected.png", ac["dpi"])

    # ------------------------------------------------------------ figure 3: medians + videos
    rep = [(c, by_cls[c]) for c in reported]
    fig, axes = plt.subplots(1, len(rep), figsize=(3.6 * len(rep), 3.8), sharey=True,
                             constrained_layout=True)
    for ax, (name, g) in zip(axes, rep, strict=True):
        col = plot.colour(name)
        per_vid = collections.defaultdict(lambda: collections.defaultdict(list))
        for o in g:
            for sg in sigmas:
                per_vid[o["video"]][sg].append(o["loss"][sg])
        vids = sorted(per_vid)
        for i, vid in enumerate(vids):
            off = (i - (len(vids) - 1) / 2) * 0.35
            ys = [plot_top(median_or_inf(per_vid[vid][sg]), s_max) for sg in sigmas]
            ax.plot([s + off for s in sigmas], ys, color=plot.OTHER, lw=0.8, zorder=1)
            ax.scatter([s + off for s in sigmas], ys, s=22, facecolor="white",
                       edgecolor=plot.TEXT_2, lw=1, zorder=2,
                       label="each video's median" if i == 0 else None)
        meds, los, his = [], [], []
        for sg in sigmas:
            vals = {k: x[sg] for k, x in per_vid.items()}
            meds.append(plot_top(median_or_inf([y for x in vals.values() for y in x]), s_max))
            lo, hi = video_bootstrap(vals, ac["n_boot"], seed, ac["ci"])
            los.append(plot_top(lo, s_max))
            his.append(plot_top(hi, s_max))
        ax.vlines(sigmas, los, his, color=col, lw=6, alpha=0.3, zorder=3,
                  label="95% interval (videos)")
        ax.plot(sigmas, meds, color=col, marker="o", ms=8, zorder=4, label="median, all objects")
        ax.axhline(s_max, color=plot.TEXT_2, lw=0.8, ls="--")
        ax.text(sigmas[-1] + 0.6, s_max + 0.15, f"above {s_max:g}:\nsurvives", fontsize=7,
                color=plot.TEXT_2, va="center")
        b, a, v = counts(g)
        ax.set_title(f"{name}: {b} boxes, {a} animals, {v} videos", fontsize=9, pad=14)
        ax.text(0.5, 1.0, f"interval: {v} videos, {distinct_resamples(v)} possible resamples "
                "- unreliable", transform=ax.transAxes, ha="center", va="bottom",
                fontsize=7.5, color=plot.TEXT_2)
        ax.set_xlabel(plot.SIGMA_LABEL)
        ax.set_xticks(sigmas)
        ax.set_xlim(sigmas[0] - 1, sigmas[-1] + 2)
    axes[0].set_ylabel("loss s (simulator units)")
    axes[0].set_ylim(-0.1, s_max + 0.35)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=8)
    fig.suptitle("Murk strength at which objects are lost, per class (lost at zero = 0)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    plot.save(fig, figs / "median_loss.png", ac["dpi"])

    # ------------------------------------------------------------ size: confound check
    edges = tertile_edges([o["area"] for o in objs.values()])
    for o in objs.values():
        o["third"] = tertile(o["area"], edges)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.1, 1, 1]})
    rng = np.random.default_rng(seed)
    order = reported + [c for c in classes if c not in reported and by_cls[c]]
    for i, c in enumerate(order):
        a = np.array([o["area"] for o in by_cls[c]])
        axes[0].scatter(a, i + rng.uniform(-0.25, 0.25, len(a)), s=8, alpha=0.4,
                        color=plot.colour(c), lw=0)
    axes[0].set_yticks(range(len(order)),
                       [f"{c} ({counts(by_cls[c])[1]} animals, {counts(by_cls[c])[2]} videos)"
                        + ("" if c in reported else " *") for c in order])
    for e in edges:
        axes[0].axvline(e, color=plot.TEXT_2, ls="--", lw=0.8)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("box area (px^2 at 960x540, log scale)")
    axes[0].set_title("Box size by class (dashed: size thirds)", fontsize=9)
    axes[0].invert_yaxis()
    for ax, sg in zip(axes[1:], (sigmas[0], sigmas[-1]), strict=True):
        for c in order:
            g = by_cls[c]
            ax.scatter([o["area"] for o in g], [plot_top(o["loss"][sg], s_max) for o in g],
                       s=10 if c in reported else 6, alpha=0.5 if c in reported else 0.25,
                       color=plot.colour(c), lw=0,
                       label=c if c in reported else ("other classes *" if c == order[-1]
                                                      else None))
        ax.axhline(s_max, color=plot.TEXT_2, lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_ylim(-0.1, s_max + 0.35)
        ax.set_xlabel("box area (px^2 at 960x540, log scale)")
        ax.set_ylabel("loss s (simulator units)\nabove dashed line = survives")
        ax.set_title(f"Loss s vs box size, blur sigma {sg:g}", fontsize=9)
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=8,
               markerscale=2)
    fig.suptitle("Box size and class overlap very little, so their effects cannot be separated"
                 "  (* counts-only classes)", x=0.01, ha="left", fontsize=11, fontweight="bold")
    plot.save(fig, figs / "size_vs_class.png", ac["dpi"])

    # size thirds (pooled; dominated by small_fish) + per class x third table
    fig, ax = plt.subplots(figsize=(5.6, 3.6), constrained_layout=True)
    size_rows, md_size = [], []
    for t, col in zip(range(3), plot.blur_colours(3), strict=True):
        g = [o for o in objs.values() if o["third"] == t]
        b, a, v = counts(g)
        mix = collections.Counter(o["cls"] for o in g).most_common(3)
        ax.plot(sigmas, [plot_top(median_or_inf([o["loss"][sg] for o in g]), s_max)
                         for sg in sigmas], color=col, marker="o",
                label=f"{THIRDS[t]}: {b} boxes, {a} animals, {v} videos\n  ("
                      + ", ".join(f"{c} {n}" for c, n in mix) + ")")
    ax.axhline(s_max, color=plot.TEXT_2, lw=0.8, ls="--")
    ax.set_ylim(-0.1, s_max + 0.35)
    ax.set_xticks(sigmas)
    ax.set_xlabel(plot.SIGMA_LABEL)
    ax.set_ylabel("median loss s (simulator units)")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_title(f"By box-size third, all classes pooled ({POOLED_NOTE})", loc="left", fontsize=9)
    plot.save(fig, figs / "size_thirds.png", ac["dpi"])
    md_size += [f"Size thirds over all {len(objs)} searched boxes: smallest <= {edges[0]:.0f} "
                f"px^2, middle <= {edges[1]:.0f} px^2, largest above (areas at 960x540).", "",
                "| class | size third | boxes | animals | videos | median loss s sigma 0 | "
                "sigma 4 | sigma 8 |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for c in order:
        for t in range(3):
            g = [o for o in by_cls[c] if o["third"] == t]
            if not g:
                continue
            b, a, v = counts(g)
            ms = [fmt_s(median_or_inf([o["loss"][sg] for o in g]), s_max)
                  for sg in (sigmas[0], sigmas[len(sigmas) // 2], sigmas[-1])]
            md_size.append(f"| {c}{'' if c in reported else ' *'} | {THIRDS[t]} | {b} | {a} | "
                           f"{v} | {' | '.join(ms)} |")
            size_rows.append({"class": c, "reported": int(c in reported), "third": THIRDS[t],
                              "boxes": b, "animals": a, "videos": v, "median_s0": ms[0],
                              "median_s4": ms[1], "median_s8": ms[2]})
    with open(res / "size_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(size_rows[0]))
        w.writeheader()
        w.writerows(size_rows)

    share_in = {c: collections.Counter(o["third"] for o in by_cls[c]) for c in reported}

    def pct(c, t):
        return f"{share_in[c][t] / len(by_cls[c]):.0%}"

    # ------------------------------------------------------------ analysis.md
    md = ["# Phase 6: breaking-point analysis (test split, main run)", "",
          "Loss s = the murk strength (simulator units) at which an object is no longer "
          f"detected by the hit rule. lost_at_zero counts as 0; survives_max as above {s_max:g}. "
          "Medians are over all objects, not over 'break' outcomes only. Blur sigma is in px at "
          "the original 1920x1080 size. Only objects found in the clean frame are searched "
          "(see `results/summary.md` for exclusions). Pooled results are "
          f"{POOLED_NOTE} ({n_small} of {len(objs)} searched boxes).", "",
          "## Reporting rule", "",
          f"Classes reported: {', '.join(reported)}. Counts only (too few to conclude):", ""]
    for c in classes:
        if not elig[c].eligible:
            e = elig[c]
            md.append(f"- {c}: {e.boxes} boxes found clean, {e.tracks} animals, {e.videos} "
                      "videos - too few to conclude.")
    md += ["", "## Per class", "",
           "Intervals: 95% percentile bootstrap over videos (whole videos resampled, "
           f"{ac['n_boot']} draws, seed {seed}). With 3-4 videos they are unreliable; each "
           "video's own median (and its number of boxes) is listed next to them.", ""]
    md += md_class
    blur_drop = {c: (median_or_inf([o["loss"][sigmas[0]] for o in by_cls[c]]),
                     median_or_inf([o["loss"][sigmas[-1]] for o in by_cls[c]])) for c in reported}
    # do the videos agree with the pooled class comparison?
    md += ["## Do the videos agree?", "",
           "Pooled medians, sigma 0 -> sigma 8: "
           + "; ".join(f"{c} {fmt_s(a, s_max)} -> {fmt_s(b, s_max)}"
                       for c, (a, b) in blur_drop.items())
           + ". Taken alone, these would say that fish lose least to blur and that starfish "
           "withstand the most murk without blur. **The videos disagree, so neither statement "
           "holds as a general one:** each pooled median is driven mostly by the video with the "
           "most boxes. Range over videos (sigma 0 median; change from sigma 0 to sigma 8):",
           ""]
    for c in reported:
        per_vid = collections.defaultdict(list)
        for o in by_cls[c]:
            per_vid[o["video"]].append(o)
        m0 = [median_or_inf([o["loss"][sigmas[0]] for o in g]) for g in per_vid.values()]
        chg = [median_or_inf([o["loss"][sigmas[-1]] for o in g])
               - median_or_inf([o["loss"][sigmas[0]] for o in g]) for g in per_vid.values()]
        chg = [x for x in chg if np.isfinite(x)]
        md.append(f"- {c} ({len(per_vid)} videos): sigma 0 median {fmt_s(min(m0), s_max)} to "
                  f"{fmt_s(max(m0), s_max)}; change {min(chg):+.2f} to {max(chg):+.2f}"
                  + (f" ({len(per_vid) - len(chg)} video(s) with survivors excluded)"
                     if len(chg) < len(per_vid) else ""))
    md += ["",
           "| class | video | boxes | animals | median loss s, sigma 0 | sigma 8 | change |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for c in reported:
        per_vid = collections.defaultdict(list)
        for o in by_cls[c]:
            per_vid[o["video"]].append(o)
        for vid, g in sorted(per_vid.items(), key=lambda kv: -len(kv[1])):
            a0 = median_or_inf([o["loss"][sigmas[0]] for o in g])
            a8 = median_or_inf([o["loss"][sigmas[-1]] for o in g])
            ch = "-" if not (np.isfinite(a0) and np.isfinite(a8)) else f"{a8 - a0:+.2f}"
            md.append(f"| {c} | {short(vid)} | {len(g)} | {len({o['track'] for o in g})} | "
                      f"{fmt_s(a0, s_max)} | {fmt_s(a8, s_max)} | {ch} |")
    md += ["", "Read class comparisons in this report as statements about these pooled "
           "medians and these few videos, not about fish, crab or starfish in general.", "",
           "## Is the blur difference between fish and the other classes box size?", "",
           "The question only applies to the pooled medians above; fish videos themselves "
           "disagree about how much blur matters.", "",
           f"- Fish boxes are large: {pct('fish', 2)} are in the largest size third. Crab "
           f"({pct('crab', 0)}) and starfish ({pct('starfish', 0)}) are almost all in the "
           "smallest third. Class and size therefore overlap very little.",
           "- The few objects outside their class's usual size are too few (and from too few "
           "animals and videos) to separate the two; see the table. They also point in "
           "different directions (e.g. large crab boxes vs large small_fish boxes at sigma 8).",
           "- Fish also differ from crab and starfish in other ways (shape, movement, "
           "contrast, which videos they appear in). **The data cannot say whether the smaller "
           "pooled blur effect on fish (not seen in every fish video) comes from box size, "
           "from the class, or from anything else "
           "that differs between these few animals and videos.** Blur in px affects small "
           "objects more by construction, so size is a plausible candidate, not a shown cause.",
           ]
    lr_path = res / "loss_reasons.csv"
    if lr_path.exists():
        lr = read_csv(lr_path)
        parts = []
        for c in reported:
            rs = [r for r in lr if r["cls"] == c]
            if rs:
                k = collections.Counter(r["reason"] for r in rs)
                parts.append(f"{c}: {k['no_detection_nearby'] / len(rs):.0%} no detection nearby, "
                             f"{k['wrong_class'] / len(rs):.0%} wrong class, "
                             f"{k['box_off_target'] / len(rs):.0%} box off target")
        md += ["- 'Lost' does not mean the same thing for each class "
               "(`results/loss_reasons.md`, at s_break, all blur levels): " + "; ".join(parts)
               + ". Fish mostly stay detected but get another class or a box that drifts off; "
               "crab and starfish detections disappear. So the fish-vs-others blur comparison "
               "also compares different kinds of failure."]
    md += ["", "### By class and size third (* = counts-only class)", ""]
    md += md_size
    md += ["", "## Figures (results/figures)", "",
           "- `failure_map.png`: share of clean-detected objects still detected over murk s "
           "(x) and blur sigma (y), one row per reported class and one pooled.",
           "- `share_detected.png`: the same shares as curves, one line per blur level.",
           "- `median_loss.png`: median loss s per blur level with 95% video-bootstrap "
           "intervals and each video's median.",
           "- `size_vs_class.png`: box size by class, and loss s against box size at sigma 0 "
           "and 8.",
           f"- `size_thirds.png`: median loss s by box-size third (pooled, {POOLED_NOTE}).",
           "- `gallery.png` (scripts/16_gallery.py): last detected vs first missed, typical and "
           "unusual cases; carries the dataset credit and licence (CC BY-SA 4.0).",
           "- `contrast_check.png` (scripts/18_contrast_check.py): rough real-water check.",
           "", "Limitations: see `results/data_report.md` (reporting rule and limitations)."]
    (res / "analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
