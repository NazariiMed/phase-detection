"""
Run classical phase detection on the bundled dataset and report performance.

    python evaluate.py                 # all images, NLM + {GMM auto, GMM known k, multi-Otsu known k}
    python evaluate.py --no-nlm        # skip denoising
    python evaluate.py --only synthetic

Outputs (in results/):
    metrics.csv            one row per (image, detector)
    overview_synthetic.png phase maps for every synthetic image
    overview_real.png      phase maps for every real image
    per_image/<name>.png   image | preprocessed | GMM auto | GMM confidence | GMM known k | Otsu known k
    RESULTS.md             summary tables

Detectors:
    gmm         automatic phase count (BIC + density-mode grouping)
    gmm_known   GMM with the phase count fixed to the reference count
    otsu_known  multi-Otsu with the phase count fixed to the reference count

Metrics (there are no pixel masks):
    n_phases_ok   phase count == INTENSITY_LEVELS (meaningful for `gmm` only)
    vf_pred       area fraction of the reference phase (see REFERENCE_PHASE)
    vf_abs_err    |vf_pred - volume_fraction|   (synthetic only)
"""

from __future__ import annotations
import argparse
import csv
import json
import logging
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phase_detection import GMMDetector, NLMPreprocessor, ThresholdDetector, load_image

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = ROOT / "results"

# Which phase `volume_fraction` in ground_truth.json describes.
# 'bright' = everything except the darkest phase, 'dark' = the darkest phase.
# polycrystal / grain_boundary have volume_fraction = 1.0 (grains tile the whole image),
# which is not an intensity-phase fraction, so they are excluded from the VF metric.
REFERENCE_PHASE = {"foam": "dark", "polycrystal": None, "grain_boundary": None}

# Number of distinct grey levels = what an intensity-based detector can find.
# ground_truth.json `n_phases` counts inclusion phases only (not the background), so it is
# not this number. Synthetic counts were read off the raw histograms; real = 3 per the
# domain expert (dark grains, light-grey phase, bright matrix; black grain-boundary lines
# are not a phase). polycrystal is a continuum of grain grey levels -> no reference.
INTENSITY_LEVELS = {
    "bimodal": 3, "core_shell": 3, "fibers": 3, "needles": 3, "particles": 3, "polygons": 3,
    "duplex": 2, "foam": 2, "graded": 2, "grain_boundary": 2, "lamellar": 2,
    "polycrystal": None,
}
REAL_LEVELS = 3


def collect():
    items = []
    for d in sorted((DATA / "synthetic").iterdir()):
        if d.is_dir():
            gt = json.loads((d / "ground_truth.json").read_text())
            items.append(("synthetic", d.name, d / f"{d.name}.tif", gt))
    for p in sorted((DATA / "real").glob("*.tif")):
        items.append(("real", p.stem, p, {"n_phases": REAL_LEVELS}))
    return items


def reference_fraction(phase_map: np.ndarray, which: str) -> float:
    return float((phase_map == 0).mean() if which == "dark" else (phase_map > 0).mean())


def reference_levels(source, name, gt):
    return REAL_LEVELS if source == "real" else INTENSITY_LEVELS.get(name)


def evaluate_one(source, name, path, gt, preprocess, max_phases):
    image = load_image(path, crop_bar=(source == "real"))
    pre = preprocess.run(image) if preprocess else image
    levels = reference_levels(source, name, gt)
    known = levels or gt["n_phases"]
    detectors = {"gmm": GMMDetector(max_phases=max_phases),
                 "gmm_known": GMMDetector(min_phases=known, max_phases=known),
                 "otsu_known": ThresholdDetector(n_phases=known)}
    rows, results = [], {}
    for det_name, det in detectors.items():
        t0 = time.perf_counter()
        res = det.run(pre)
        dt = time.perf_counter() - t0
        results[det_name] = res
        fractions = [float((res.phase_map == k).mean()) for k in range(res.n_phases)]
        row = {
            "source": source, "image": name, "detector": det_name,
            "n_phases_pred": res.n_phases,
            "phase_fractions": " ".join(f"{f:.3f}" for f in fractions),
            "mean_confidence": round(float(res.confidence.mean()), 3),
            "seconds": round(dt, 2),
            "n_phases_gt": "", "n_phases_ok": "", "vf_gt": "", "vf_pred": "", "vf_abs_err": "",
        }
        if levels is not None:
            row["n_phases_gt"] = levels
            row["n_phases_ok"] = int(res.n_phases == levels)
        if source == "synthetic":
            which = REFERENCE_PHASE.get(name, "bright")
            if which is not None:
                vf = reference_fraction(res.phase_map, which)
                row["vf_gt"] = round(gt["volume_fraction"], 3)
                row["vf_pred"] = round(vf, 3)
                row["vf_abs_err"] = round(abs(vf - gt["volume_fraction"]), 3)
        rows.append(row)
    return image, pre, results, rows


def plot_one(name, image, pre, results, path):
    gmm, gmm_k, otsu_k = results["gmm"], results["gmm_known"], results["otsu_known"]
    panels = [
        (image, "input", "gray", None),
        (pre, "preprocessed", "gray", None),
        (gmm.phase_map, f"GMM auto ({gmm.n_phases} phases)", "viridis", None),
        (gmm.confidence, "GMM auto confidence", "magma", (0, 1)),
        (gmm_k.phase_map, f"GMM, k={gmm_k.n_phases}", "viridis", None),
        (otsu_k.phase_map, f"multi-Otsu, k={otsu_k.n_phases}", "viridis", None),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4.2))
    for ax, (img, title, cmap, lim) in zip(axes, panels):
        vmin, vmax = lim if lim else (None, None)
        ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def plot_overview(entries, path):
    n = len(entries)
    aspect = entries[0][1].shape[0] / entries[0][1].shape[1]
    fig, axes = plt.subplots(n, 4, figsize=(12, 3 * n * aspect + 0.4))
    axes = np.atleast_2d(axes)
    for row, (name, image, results) in zip(axes, entries):
        row[0].imshow(image, cmap="gray")
        row[0].set_ylabel(name, fontsize=11)
        row[1].imshow(results["gmm"].phase_map, cmap="viridis", interpolation="nearest")
        row[1].set_xlabel(f"{results['gmm'].n_phases} phases")
        row[2].imshow(results["gmm_known"].phase_map, cmap="viridis", interpolation="nearest")
        row[3].imshow(results["otsu_known"].phase_map, cmap="viridis", interpolation="nearest")
        for ax in row:
            ax.set_xticks([]); ax.set_yticks([])
    axes[0, 0].set_title("input")
    axes[0, 1].set_title("GMM auto")
    axes[0, 2].set_title("GMM, known k")
    axes[0, 3].set_title("multi-Otsu, known k")
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


def write_markdown(rows, path, nlm):
    def table(rs, cols):
        out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        out += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rs]
        return "\n".join(out)

    lines = [f"# Results\n\nPreprocessing: {'NLM (auto h)' if nlm else 'none'}\n"]
    syn = [r for r in rows if r["source"] == "synthetic"]
    real = [r for r in rows if r["source"] == "real"]
    lines.append("## Automatic phase count (`gmm`)\n")
    lines.append("| set | correct |\n|---|---|")
    for label, rs in (("synthetic", syn), ("real", real)):
        rs = [r for r in rs if r["detector"] == "gmm" and r["n_phases_ok"] != ""]
        if rs:
            lines.append(f"| {label} | {sum(r['n_phases_ok'] for r in rs)}/{len(rs)} |")
    if syn:
        lines.append("\n## Volume fraction (synthetic)\n")
        lines.append("| detector | mean VF abs err | max VF abs err |\n|---|---|---|")
        for det in ("gmm", "gmm_known", "otsu_known"):
            errs = [r["vf_abs_err"] for r in syn if r["detector"] == det and r["vf_abs_err"] != ""]
            lines.append(f"| {det} | {np.mean(errs):.3f} | {np.max(errs):.3f} |")
        lines.append("\n## Synthetic, per image\n")
        lines.append(table(syn, ["image", "detector", "n_phases_gt", "n_phases_pred",
                                 "vf_gt", "vf_pred", "vf_abs_err", "mean_confidence", "seconds"]))
    if real:
        lines.append("\n## Real (reference: 3 phases, no masks)\n")
        lines.append(table(real, ["image", "detector", "n_phases_pred", "phase_fractions",
                                  "mean_confidence", "seconds"]))
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-nlm", action="store_true", help="skip NLM denoising")
    ap.add_argument("--only", choices=["synthetic", "real"])
    ap.add_argument("--max-phases", type=int, default=5)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    preprocess = None if args.no_nlm else NLMPreprocessor()
    (OUT / "per_image").mkdir(parents=True, exist_ok=True)
    rows, overview = [], {"synthetic": [], "real": []}
    for source, name, path, gt in collect():
        if args.only and source != args.only:
            continue
        print(f"[{source}] {name} ...", flush=True)
        image, pre, results, rs = evaluate_one(source, name, path, gt, preprocess, args.max_phases)
        rows += rs
        plot_one(name, image, pre, results, OUT / "per_image" / f"{name}.png")
        overview[source].append((name, image, results))

    with open(OUT / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for source, entries in overview.items():
        if entries:
            plot_overview(entries, OUT / f"overview_{source}.png")
    write_markdown(rows, OUT / "RESULTS.md", nlm=not args.no_nlm)
    print((OUT / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()
