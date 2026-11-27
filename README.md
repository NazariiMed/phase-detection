# phase-detection

Classical (non-ML) pixel-level phase detection for micrographs. This is a standalone copy of
Stage 1–2 of `rec_tools/reconstruction` (`pipeline/preprocessing/nlm.py` and
`pipeline/detection/`), packaged with a dataset and an evaluation script for handover.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python evaluate.py              # ~2 min; writes results/
python evaluate.py --no-nlm     # without denoising
python evaluate.py --only real
```

Use from code:

```python
from phase_detection import load_image, NLMPreprocessor, GMMDetector

img = load_image("data/real/1.tif", crop_bar=True)     # -> (H, W) uint8
res = GMMDetector(min_phases=2, max_phases=2).run(NLMPreprocessor().run(img))
res.phase_map, res.n_phases, res.confidence             # labels sorted darkest-first
```

## Algorithms

| | `GMMDetector` (`gmm.py`) | `ThresholdDetector` (`threshold.py`) |
|---|---|---|
| idea | 1-D Gaussian mixture on intensities; phase count chosen by BIC over `min_phases..max_phases`; per-pixel posteriors smoothed spatially (`spatial_sigma`), then argmax | multi-Otsu thresholds, `n_phases` fixed |
| confidence | max smoothed posterior | distance to nearest threshold, normalised |
| speed (512²) | 0.3–0.7 s at k=2, 3–15 s with BIC search | ~10 ms |

Preprocessing is non-local means (`nlm.py`) with `h` estimated from the noise level, the
default in `reconstruction/config.yaml`.

`io.py` is new code:
- `to_uint8` percentile-stretches the 16-bit real tiffs to uint8. The detectors (and NLM's `/255`)
  assume uint8. The original pipeline did not convert 16-bit images, so this is a fix.
- `crop_databar` removes the black SEM info bar at the bottom of the real images (rows 768–886).
  Without it the bar comes out as a "dark phase" covering about 12% of the image.

## Dataset

```
data/
  synthetic/<type>/<type>.tif + ground_truth.json   12 images, 512×512 uint8 (copied from rec_tools/synthetic/data)
  real/1.tif … 8.tif                                8 SEM BSE images, 1024×887 uint16 (from rec_tools/data)
```

Synthetic ground truth contains only `n_phases` (2 for every image) and `volume_fraction`.
There are **no pixel masks**, so the evaluation is limited to phase count and area fraction.
`volume_fraction` refers to the bright phase, except for `foam`, where it is the pores (the dark phase).
For `polycrystal` and `grain_boundary` it is 1.0 (grains cover the whole image), so those two are
left out of the VF metric. The mapping is in `REFERENCE_PHASE` in `evaluate.py`.
The real images have no ground truth.

## Results (NLM + detector)

Full tables: [`results/RESULTS.md`](results/RESULTS.md), raw: `results/metrics.csv`,
figures: `results/overview_*.png`, `results/per_image/*.png`.

Synthetic (12 images):

| detector | n_phases correct | mean VF abs err | max VF abs err |
|---|---|---|---|
| GMM + BIC (2..5) — pipeline default | **0/12** | 0.245 | 0.943 |
| GMM, k=2 fixed | 12/12 | 0.016 | 0.036 |
| multi-Otsu, k=2 | 12/12 | **0.012** | 0.052 |

Real images: GMM k=2 and Otsu agree to within 0.5–2 pp on the dark-phase fraction (7–27%
depending on the image). GMM + BIC again picks 5 phases on every image.

![synthetic](results/overview_synthetic.png)
![real](results/overview_real.png)

## Findings / open issues

1. **BIC over-segments every image.** With ~250k–800k pixels, BIC's complexity penalty is
   too small compared with the likelihood gain from fitting non-Gaussian peaks (noise tails,
   blurred boundaries, NLM artefacts) with extra components. In that case it hits `max_phases`, and the
   "bright = not darkest" fraction becomes meaningless (needles: 0.97 vs 0.024, because the darkest
   component is a thin halo, not the matrix). Possible fixes: fit on a subsample; merge components whose
   means are closer than k·σ; use a stronger penalty (e.g. BIC × factor) or the elbow of the BIC curve;
   or pick k from the histogram peaks.
2. **When the phase count is known, both methods work.** Otsu is 30–70× faster and slightly more accurate
   on VF. GMM gives a usable confidence map. Otsu "confidence" is just distance to the threshold and
   is low everywhere (mean ~0.3–0.5).
3. GMM at k=2 overestimates thin or small bright features (fibers, needles, particles: +2–4 pp),
   because `spatial_sigma=2` smoothing widens them. Otsu underestimates them slightly.
4. `polygons`: Otsu underestimates by 5 pp, while GMM is within 1 pp.
5. Some real images (e.g. `results/per_image/4.png`) show dark pores, a mid-grey phase and dark grain-boundary lines. A 3-phase
   model may be physically right there, but there's no ground truth to check against.
6. `rec_tools/data/cut.png` (RGBA screenshot) was not included.
