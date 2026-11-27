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
data/synthetic/<type>/<type>.tif + ground_truth.json   12 images, 512×512 (from rec_tools/synthetic/data)
data/real/1.tif … 8.tif                                8 SEM BSE images, 1024×887, 16-bit (from rec_tools/data)
```

Phase counts used in fixed mode (`run.py`):
- **synthetic:** 3 for core_shell (matrix, shell, core) and for fibers, needles, particles and
  polygons (matrix + two inclusion intensities, 160 and 220); 2 for the rest. bimodal is 2 (matrix +
  particles): its small particles are drawn greyer (~160) than the large ones (~200), but it is one phase.
  `ground_truth.json` `n_phases` is not usable here: the generator writes its `--n_phases` argument
  (default 2) into every file regardless of type. polycrystal is really a continuum of grain grey levels
  and uses 2.
- **real:** always 3 (dark grains, light-grey phase, bright matrix).

## Results

[`results/summary.md`](results/summary.md) and one figure per image in `results/` (input | auto | fixed).

| | auto | fixed |
|---|---|---|
| synthetic (11, without polycrystal) | right phase count on 11/11 | — |
| real (3 phases) | right phase count, correctly split, on 3/8 (4, 5, 6); the others merge the light-grey phase into the bright one | consistent split on all 8: dark 8–34%, light-grey 25–41%, bright 38–62% |

In fixed mode the synthetic inclusion fractions (sum of all phases except the darkest; for foam, the darkest
phase) are within 1.5 pp of `volume_fraction`, with two exceptions:
- **polygons:** 5 pp low, because anti-aliased edges get assigned to the background.
- **needles:** 1.5 pp low, because the needle edges blurred by NLM get assigned to the background.

## Notes

- There are no pixel masks, so per-pixel accuracy is unverified, especially on the real images.
- With a wrong `n_phases` the map still looks plausible. A phase covering only a few % of the image,
  or confidence dropping across whole regions rather than just at boundaries, are signs the count is wrong.
- Using spatial information to make auto mode work on the real images was tried (sampling only
  low-gradient pixels; per-region medians from SLIC/watershed). It finds the light-grey phase on some
  images, but then splits the black grain-boundary lines off as an extra phase, and it loses thin
  synthetic features. It was not kept.
- The original `rec_tools/reconstruction/pipeline/detection/gmm.py` is unchanged and still uses BIC's
  count directly as the phase count.
