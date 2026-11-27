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
| idea | 1-D Gaussian mixture on intensities; posteriors smoothed spatially (`spatial_sigma`), then argmax | multi-Otsu thresholds |
| phase count | automatic (see below), or fixed with `min_phases == max_phases` | fixed `n_phases` |
| confidence | max smoothed posterior | distance to nearest threshold, normalised |
| speed | 0.5–0.9 s auto / ~0.1 s fixed (512²); 0.7–1.8 s / 0.3 s (1024×768) | 10–30 ms |

### Automatic phase count

BIC answers "how many Gaussians describe this histogram", not "how many phases are there". With
10⁵+ pixels its penalty (≈3·ln n per component) is negligible, so it always adds components for
skewed peaks, noise tails and mixed boundary pixels. The original code used the BIC count directly
as the phase count, and it got 0/12 synthetic images right.

The detector now separates the two questions:

1. BIC picks the number of **components** (`min_phases..max_components`, default 6). It is fitted on a
   50k-pixel subsample with a fixed seed (faster and reproducible). It uses a variance floor
   `reg_covar=4` (σ ≥ 2 grey levels) because NLM creates perfectly flat regions that otherwise get
   zero-width components.
2. **Phases are the prominent modes of the fitted density.** Two neighbouring modes merge when the valley
   between them is higher than `prominence` (0.7) × the lower peak. Each component belongs to
   the mode basin its mean falls in, and a phase's posterior is the sum of its components'.

The count is clamped to `min_phases..max_phases`. If fewer modes than `min_phases` are found, a GMM
with `min_phases` components is fitted instead.

**Limitation:** a phase that shows up only as a *shoulder* of a neighbouring peak, not as a peak of
its own, is not counted. This happens on 5 of the 8 real images (see results). If the count is known,
fix it.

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

Synthetic ground truth contains only `n_phases` and `volume_fraction`, with **no pixel masks**.
`n_phases` counts the *inclusion* phases and leaves out the background, so it is not the number of
grey levels. bimodal, core_shell, fibers, needles, particles and polygons have background plus two
inclusion intensities, i.e. **3 levels**. The reference count used for scoring is `INTENSITY_LEVELS` in
`evaluate.py`, read off the raw histograms. polycrystal is a continuum of grain grey levels and has no
reference.

`volume_fraction` refers to all inclusions (everything except the darkest phase), except for `foam`,
where it refers to the pores (the darkest phase). For `polycrystal` and `grain_boundary` it is 1.0, so
those two are left out of the VF metric (`REFERENCE_PHASE`).

Real images: **3 phases** according to domain knowledge: dark grains, a light-grey phase and the
bright matrix. The black grain-boundary lines are not a phase. There are no masks.

## Results (NLM + detector)

Full tables: [`results/RESULTS.md`](results/RESULTS.md), raw: `results/metrics.csv`,
figures: `results/overview_*.png`, `results/per_image/*.png`.

Detectors: `gmm` = automatic count, `gmm_known` / `otsu_known` = count fixed to the reference.

Automatic phase count (`gmm`):

| | before (BIC = phase count) | now (BIC + mode grouping) |
|---|---|---|
| synthetic (11 with a reference) | 0/11 | **11/11** |
| real (reference 3) | 0/8 | 4/8 (3/8 split correctly) |

Synthetic volume fraction:

| detector | mean VF abs err | max VF abs err |
|---|---|---|
| gmm (auto) | 0.014 | 0.055 |
| gmm_known | 0.014 | 0.055 |
| otsu_known | **0.012** | 0.052 |

Real images:
- Auto mode finds dark / light-grey / bright on 4, 5 and 6. On 1, 2, 3 and 8 it merges the light-grey
  phase into the bright matrix and returns 2. On 7 it returns 3, but the extra two are the boundary
  tail (~2%) and the transition band (~3%), with light-grey still merged into bright. So the count is right
  by accident.
- With k=3 fixed, GMM gives a consistent split on all 8: dark 8–34%, light-grey 25–41%,
  bright 38–62%. Otsu k=3 agrees to within ~6 pp, except on image 4, where Otsu puts the dark
  threshold at the black boundary lines.

![synthetic](results/overview_synthetic.png)
![real](results/overview_real.png)

## Findings / open issues

1. **For the real images, use a fixed count: `GMMDetector(min_phases=3, max_phases=3)`.** From the
   intensity histogram alone, the light-grey phase is a shoulder of the bright peak in 5/8 images,
   so no histogram-only rule can count it reliably. I tried BIC on the full image, up to 10
   components, and a "split well-separated shoulders" rule; none was stable across subsamples.
   Making auto mode work on these images needs spatial information, e.g. a GMM on
   (intensity, local mean, local std) or region-level statistics.
2. **When the count is known, GMM and Otsu are equally accurate.** Otsu is ~10× faster. GMM gives
   a usable confidence map; Otsu "confidence" is just distance to the threshold (mean 0.2–0.6).
3. `polygons`: both methods underestimate the inclusion fraction by 5 pp. Polygon edges are anti-aliased
   and get assigned to the background.
4. `needles`: GMM assigns the needle edges (blurred by NLM) to the background, so the
   inclusion fraction is 0.009 vs 0.024.
5. The detector was changed only in this repo. `rec_tools/reconstruction/pipeline/detection/gmm.py` still
   has the old BIC = phase count logic.
6. `rec_tools/data/cut.png` (RGBA screenshot) was not included.
