# phase-detection

Classical (non-ML) pixel-level phase detection for micrographs: non-local-means denoising followed by
a Gaussian mixture model on pixel intensities. Extracted from `rec_tools/reconstruction`
(`pipeline/preprocessing/nlm.py`, `pipeline/detection/gmm.py`) for handover.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py                                     # all images in data/, ~1 min -> results/
python run.py my_image.tif --phases 3 --crop-bar  # your own image
```

From code:

```python
from phase_detection import load_image, NLMPreprocessor, GMMDetector

img = NLMPreprocessor().run(load_image("data/real/1.tif", crop_bar=True))
res = GMMDetector(n_phases=3).run(img)      # fixed;  GMMDetector() = auto
res.phase_map    # (H, W) int, 0 = darkest phase
res.confidence   # (H, W) float, max posterior after smoothing
```

## How it works

| step | file | what |
|---|---|---|
| load | `io.py` | 16-bit → uint8 (percentile stretch); optional `crop_bar` removes the SEM info bar, which otherwise shows up as a "phase" |
| denoise | `nlm.py` | non-local means, strength estimated from the image noise |
| detect | `gmm.py` | 1-D GMM on intensities → per-pixel phase probabilities → Gaussian smoothing (`spatial_sigma=2`) → argmax |

**Fixed mode** (`n_phases=k`): one GMM with k components, one component per phase, no BIC. **Use this
whenever the number of phases is known.**

**Auto mode** (`n_phases=None`): BIC picks the number of Gaussian components (2–6). Those are then
grouped into phases, one per clear peak of the fitted intensity distribution. Using BIC's count
directly as the phase count does not work: with this many pixels it always adds components for noise,
blurred boundaries and skewed peaks. The grouping step fixes that for the synthetic images. It fails
when a phase is only a bump on the side of another peak, which is the case for the light-grey phase in
most of the real images.

## Data

```
data/synthetic/<type>/<type>.tif        12 images, 512×512, from reconstruction/synthetic/generate.py
                      phases.tif        pixel ground truth: phase id per pixel, 0 = darkest
                      ground_truth.json n_phases, phase_intensities, phase_fractions, volume_fraction, grains
data/real/1.tif … 8.tif                 8 SEM BSE images, 1024×887, 16-bit (from rec_tools/data)
```

A phase is one grey level of the noise-free synthetic image. For example, core_shell has 3 phases
(matrix, shell, core), and bimodal has 3 (matrix; large particles at 200; small particles at 160).
Fixed mode uses `n_phases` from `ground_truth.json` for synthetic images and **3** for the real ones
(dark grains, light-grey phase, bright matrix).

## Results

[`results/summary.md`](results/summary.md) and one figure per image in `results/` (input | auto | fixed).

| | auto | fixed |
|---|---|---|
| synthetic (12) | right phase count on 12/12 | pixel accuracy 99.1–100% (vs `phases.tif`) |
| real (3 phases) | right phase count, correctly split, on 3/8 (4, 5, 6); the others merge the light-grey phase into the bright one | consistent split on all 8: dark 8–34%, light-grey 25–41%, bright 38–62% |

On synthetic images the remaining errors are at phase boundaries. Needles are the worst case
(99.1%): their thin edges, blurred by NLM, go to the background, so the needle phases come out at
0.7% + 0.8% instead of 1.1% + 1.2%.

## Notes

- The real images have no pixel masks, so per-pixel accuracy is verified on synthetic data only.
- With a wrong `n_phases` the map still looks plausible. A phase covering only a few % of the image,
  or confidence dropping across whole regions rather than just at boundaries, are signs the count is wrong.
- Using spatial information to make auto mode work on the real images was tried (sampling only
  low-gradient pixels; per-region medians from SLIC/watershed). It finds the light-grey phase on some
  images, but then splits the black grain-boundary lines off as an extra phase, and it loses thin
  synthetic features. It was not kept.
- The original `rec_tools/reconstruction/pipeline/detection/gmm.py` is unchanged and still uses BIC's
  count directly as the phase count.
