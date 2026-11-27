"""
Run classical phase detection on the bundled dataset and report performance.

    python evaluate.py                 # all images, NLM + GMM and NLM + threshold
    python evaluate.py --no-nlm        # skip denoising
    python evaluate.py --only synthetic

Outputs (in results/):
    metrics.csv            one row per (image, detector)
    overview_synthetic.png phase maps for every synthetic image
    overview_real.png      phase maps for every real image
    per_image/<name>.png   image | preprocessed | GMM map | GMM confidence | threshold map
    RESULTS.md             summary tables

Synthetic ground truth only has `n_phases` and `volume_fraction`, so the metrics are:
    n_phases_ok   detector found the right number of phases (GMM only; threshold is fixed to 2)
    vf_pred       area fraction of the reference phase (see REFERENCE_PHASE)
    vf_abs_err    |vf_pred - volume_fraction|
Real images have no ground truth; they are reported with phase fractions and mean confidence.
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


def collect():
    items = []
    for d in sorted((DATA / "synthetic").iterdir()):
        if d.is_dir():
            gt = json.loads((d / "ground_truth.json").read_text())
            items.append(("synthetic", d.name, d / f"{d.name}.tif", gt))
    for p in sorted((DATA / "real").glob("*.tif")):
        items.append(("real", p.stem, p, None))
    return items


def reference_fraction(phase_map: np.ndarray, which: str) -> float:
    return float((phase_map == 0).mean() if which == "dark" else (phase_map > 0).mean())


def evaluate_one(source, name, path, gt, preprocess, detectors):
    image = load_image(path, crop_bar=(source == "real"))
    pre = preprocess.run(image) if preprocess else image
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
        if gt is not None:
            row["n_phases_gt"] = gt["n_phases"]
            row["n_phases_ok"] = int(res.n_phases == gt["n_phases"])
            which = REFERENCE_PHASE.get(name, "bright")
            if which is not None:
                vf = reference_fraction(res.phase_map, which)
                row["vf_gt"] = round(gt["volume_fraction"], 3)
                row["vf_pred"] = round(vf, 3)
                row["vf_abs_err"] = round(abs(vf - gt["volume_fraction"]), 3)
        rows.append(row)
    return image, pre, results, rows


def plot_one(name, image, pre, results, path):
    gmm, gmm2, thr = results["gmm"], results["gmm_k2"], results["threshold"]
    panels = [
        (image, "input", "gray", None),
        (pre, "preprocessed", "gray", None),
        (gmm.phase_map, f"GMM + BIC ({gmm.n_phases} phases)", "viridis", None),
        (gmm.confidence, "GMM + BIC confidence", "magma", (0, 1)),
        (gmm2.phase_map, "GMM, k=2", "viridis", None),
        (thr.phase_map, "multi-Otsu, k=2", "viridis", None),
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
        row[2].imshow(results["gmm_k2"].phase_map, cmap="viridis", interpolation="nearest")
        row[3].imshow(results["threshold"].phase_map, cmap="viridis", interpolation="nearest")
        for ax in row:
            ax.set_xticks([]); ax.set_yticks([])
    axes[0, 0].set_title("input")
    axes[0, 1].set_title("GMM + BIC")
    axes[0, 2].set_title("GMM, k=2")
    axes[0, 3].set_title("multi-Otsu, k=2")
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
    if syn:
        lines.append("## Summary (synthetic)\n")
        lines.append("| detector | n_phases correct | mean VF abs err | max VF abs err |\n|---|---|---|---|")
        for det in ("gmm", "gmm_k2", "threshold"):
            rs = [r for r in syn if r["detector"] == det]
            errs = [r["vf_abs_err"] for r in rs if r["vf_abs_err"] != ""]
            ok = sum(r["n_phases_ok"] for r in rs)
            lines.append(f"| {det} | {ok}/{len(rs)} | {np.mean(errs):.3f} | {np.max(errs):.3f} |")
        lines.append("\n## Synthetic, per image\n")
        lines.append(table(syn, ["image", "detector", "n_phases_gt", "n_phases_pred",
                                 "vf_gt", "vf_pred", "vf_abs_err", "mean_confidence", "seconds"]))
    real = [r for r in rows if r["source"] == "real"]
    if real:
        lines.append("\n## Real (no ground truth)\n")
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
    detectors = {"gmm": GMMDetector(max_phases=args.max_phases),
                 "gmm_k2": GMMDetector(min_phases=2, max_phases=2),
                 "threshold": ThresholdDetector(n_phases=2)}

    (OUT / "per_image").mkdir(parents=True, exist_ok=True)
    rows, overview = [], {"synthetic": [], "real": []}
    for source, name, path, gt in collect():
        if args.only and source != args.only:
            continue
        print(f"[{source}] {name} ...", flush=True)
        image, pre, results, rs = evaluate_one(source, name, path, gt, preprocess, detectors)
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
