"""
Phase detection on the bundled dataset: NLM denoising + GMM, in auto and fixed mode.

    python run.py                      # every image in data/, both modes
    python run.py my.tif --phases 3    # one image of your own

Writes results/<name>.png (input | auto | fixed) and results/summary.md.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phase_detection import GMMDetector, NLMPreprocessor, load_image

ROOT = Path(__file__).parent
OUT = ROOT / "results"

# Phases per synthetic image. Not taken from ground_truth.json: the generator writes its
# --n_phases CLI argument (default 2) into every file regardless of type.
# bimodal: matrix + particles (small particles are drawn greyer, ~160 vs ~200, same phase).
# core_shell: matrix + shell + core. particles/fibers/needles/polygons: matrix + two
# inclusion intensities (160, 220). polycrystal is a continuum of grain grey levels.
SYNTHETIC_PHASES = {
    "core_shell": 3, "fibers": 3, "needles": 3, "particles": 3, "polygons": 3,
    "bimodal": 2, "duplex": 2, "foam": 2, "graded": 2, "grain_boundary": 2, "lamellar": 2,
    "polycrystal": 2,
}
REAL_PHASES = 3   # dark grains, light-grey phase, bright matrix


def dataset():
    """(name, path, n_phases, crop_bar, ground_truth volume fraction or None)"""
    for d in sorted((ROOT / "data" / "synthetic").iterdir()):
        if d.is_dir():
            vf = json.loads((d / "ground_truth.json").read_text())["volume_fraction"]
            yield d.name, d / f"{d.name}.tif", SYNTHETIC_PHASES[d.name], False, vf
    for p in sorted((ROOT / "data" / "real").glob("*.tif")):
        yield f"real_{p.stem}", p, REAL_PHASES, True, None


def fractions(res):
    return " ".join(f"{(res.phase_map == k).mean():.3f}" for k in range(res.n_phases))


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
    lines = ["| image | auto phases | auto fractions | fixed phases | fixed fractions | GT volume fraction |",
             "|---|---|---|---|---|---|"]
    for name, path, n_phases, crop_bar, vf in items:
        image = nlm.run(load_image(path, crop_bar=crop_bar))
        auto = GMMDetector().run(image)
        fixed = GMMDetector(n_phases=n_phases).run(image)
        save_figure(name, image, auto, fixed)
        line = (f"| {name} | {auto.n_phases} | {fractions(auto)} | {fixed.n_phases} | "
                f"{fractions(fixed)} | {'' if vf is None else f'{vf:.3f}'} |")
        lines.append(line)
        print(line, flush=True)

    (OUT / "summary.md").write_text(
        "Phase fractions are listed darkest phase first.\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
