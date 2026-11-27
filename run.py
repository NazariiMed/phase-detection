"""
Phase detection on the bundled dataset: NLM denoising + GMM, in auto and fixed mode.

    python run.py                      # every image in data/, both modes
    python run.py my.tif --phases 3    # one image of your own

Writes results/<name>.png (input | auto | fixed) and results/summary.md.
Synthetic images are compared with their ground truth (ground_truth.json, phases.tif).
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile

from phase_detection import GMMDetector, NLMPreprocessor, load_image

ROOT = Path(__file__).parent
OUT = ROOT / "results"

REAL_PHASES = 3   # dark grains, light-grey phase, bright matrix


def dataset():
    """(name, path, n_phases, crop_bar, ground-truth phase map or None)"""
    for d in sorted((ROOT / "data" / "synthetic").iterdir()):
        if d.is_dir():
            n_phases = json.loads((d / "ground_truth.json").read_text())["n_phases"]
            yield d.name, d / f"{d.name}.tif", n_phases, False, tifffile.imread(d / "phases.tif")
    for p in sorted((ROOT / "data" / "real").glob("*.tif")):
        yield f"real_{p.stem}", p, REAL_PHASES, True, None


def fractions(phase_map, n_phases):
    return " ".join(f"{(phase_map == k).mean():.3f}" for k in range(n_phases))


def save_figure(name, image, auto, fixed):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2 * image.shape[0] / image.shape[1] + 0.6))
    for ax, img, title, cmap in [
        (axes[0], image, "input (NLM)", "gray"),
        (axes[1], auto.phase_map, f"auto: {auto.n_phases} phases", "viridis"),
        (axes[2], fixed.phase_map, f"fixed: {fixed.n_phases} phases", "viridis"),
    ]:
        ax.imshow(img, cmap=cmap, interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=80)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", nargs="?", type=Path, help="run on one image instead of data/")
    ap.add_argument("--phases", type=int, help="number of phases for fixed mode")
    ap.add_argument("--crop-bar", action="store_true", help="remove SEM info bar")
    args = ap.parse_args()

    if args.image:
        if args.phases is None:
            ap.error("--phases is required with an image")
        items = [(args.image.stem, args.image, args.phases, args.crop_bar, None)]
    else:
        items = list(dataset())

    OUT.mkdir(exist_ok=True)
    nlm = NLMPreprocessor()
    lines = ["| image | phases | GT fractions | auto phases | auto fractions | fixed fractions "
             "| fixed pixel accuracy |",
             "|---|---|---|---|---|---|---|"]
    for name, path, n_phases, crop_bar, truth in items:
        image = nlm.run(load_image(path, crop_bar=crop_bar))
        auto = GMMDetector().run(image)
        fixed = GMMDetector(n_phases=n_phases).run(image)
        save_figure(name, image, auto, fixed)
        # phase ids are darkest-first in both the detector output and phases.tif
        gt_fr = "" if truth is None else fractions(truth, n_phases)
        acc = "" if truth is None else f"{(fixed.phase_map == truth).mean():.3f}"
        line = (f"| {name} | {n_phases} | {gt_fr} | {auto.n_phases} | "
                f"{fractions(auto.phase_map, auto.n_phases)} | "
                f"{fractions(fixed.phase_map, n_phases)} | {acc} |")
        lines.append(line)
        print(line, flush=True)

    (OUT / "summary.md").write_text(
        "Phase fractions are listed darkest phase first.\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
