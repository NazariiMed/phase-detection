# Results

Preprocessing: NLM (auto h)

## Automatic phase count (`gmm`)

| set | correct |
|---|---|
| synthetic | 11/11 |
| real | 4/8 |

## Volume fraction (synthetic)

| detector | mean VF abs err | max VF abs err |
|---|---|---|
| gmm | 0.014 | 0.055 |
| gmm_known | 0.014 | 0.055 |
| otsu_known | 0.012 | 0.052 |

## Synthetic, per image

| image | detector | n_phases_gt | n_phases_pred | vf_gt | vf_pred | vf_abs_err | mean_confidence | seconds |
|---|---|---|---|---|---|---|---|---|
| bimodal | gmm | 3 | 3 | 0.12 | 0.105 | 0.015 | 0.976 | 0.77 |
| bimodal | gmm_known | 3 | 3 | 0.12 | 0.105 | 0.015 | 0.976 | 0.11 |
| bimodal | otsu_known | 3 | 3 | 0.12 | 0.11 | 0.01 | 0.568 | 0.01 |
| core_shell | gmm | 3 | 3 | 0.201 | 0.189 | 0.012 | 0.95 | 0.51 |
| core_shell | gmm_known | 3 | 3 | 0.201 | 0.189 | 0.012 | 0.95 | 0.11 |
| core_shell | otsu_known | 3 | 3 | 0.201 | 0.19 | 0.011 | 0.551 | 0.01 |
| duplex | gmm | 2 | 2 | 0.4 | 0.4 | 0.0 | 0.962 | 0.84 |
| duplex | gmm_known | 2 | 2 | 0.4 | 0.4 | 0.0 | 0.962 | 0.08 |
| duplex | otsu_known | 2 | 2 | 0.4 | 0.4 | 0.0 | 0.452 | 0.01 |
| fibers | gmm | 3 | 3 | 0.05 | 0.039 | 0.011 | 0.978 | 0.72 |
| fibers | gmm_known | 3 | 3 | 0.05 | 0.039 | 0.011 | 0.978 | 0.1 |
| fibers | otsu_known | 3 | 3 | 0.05 | 0.043 | 0.006 | 0.525 | 0.01 |
| foam | gmm | 2 | 2 | 0.307 | 0.293 | 0.013 | 0.96 | 0.88 |
| foam | gmm_known | 2 | 2 | 0.307 | 0.293 | 0.013 | 0.96 | 0.08 |
| foam | otsu_known | 2 | 2 | 0.307 | 0.294 | 0.013 | 0.508 | 0.01 |
| graded | gmm | 2 | 2 | 0.126 | 0.116 | 0.01 | 0.974 | 0.71 |
| graded | gmm_known | 2 | 2 | 0.126 | 0.116 | 0.01 | 0.974 | 0.08 |
| graded | otsu_known | 2 | 2 | 0.126 | 0.117 | 0.008 | 0.353 | 0.01 |
| grain_boundary | gmm | 2 | 2 |  |  |  | 0.929 | 0.76 |
| grain_boundary | gmm_known | 2 | 2 |  |  |  | 0.929 | 0.08 |
| grain_boundary | otsu_known | 2 | 2 |  |  |  | 0.643 | 0.01 |
| lamellar | gmm | 2 | 2 | 0.502 | 0.502 | 0.0 | 0.896 | 0.55 |
| lamellar | gmm_known | 2 | 2 | 0.502 | 0.502 | 0.0 | 0.896 | 0.09 |
| lamellar | otsu_known | 2 | 2 | 0.502 | 0.502 | 0.0 | 0.502 | 0.01 |
| needles | gmm | 3 | 3 | 0.024 | 0.009 | 0.015 | 0.984 | 0.68 |
| needles | gmm_known | 3 | 3 | 0.024 | 0.009 | 0.015 | 0.984 | 0.13 |
| needles | otsu_known | 3 | 3 | 0.024 | 0.018 | 0.006 | 0.49 | 0.01 |
| particles | gmm | 3 | 3 | 0.228 | 0.215 | 0.013 | 0.964 | 0.74 |
| particles | gmm_known | 3 | 3 | 0.228 | 0.215 | 0.013 | 0.965 | 0.1 |
| particles | otsu_known | 3 | 3 | 0.228 | 0.217 | 0.012 | 0.527 | 0.01 |
| polycrystal | gmm |  | 5 |  |  |  | 0.957 | 0.85 |
| polycrystal | gmm_known |  | 2 |  |  |  | 0.938 | 0.14 |
| polycrystal | otsu_known |  | 2 |  |  |  | 0.526 | 0.01 |
| polygons | gmm | 3 | 3 | 0.23 | 0.175 | 0.055 | 0.964 | 0.83 |
| polygons | gmm_known | 3 | 3 | 0.23 | 0.175 | 0.055 | 0.964 | 0.12 |
| polygons | otsu_known | 3 | 3 | 0.23 | 0.178 | 0.052 | 0.536 | 0.01 |

## Real (reference: 3 phases, no masks)

| image | detector | n_phases_pred | phase_fractions | mean_confidence | seconds |
|---|---|---|---|---|---|
| 1 | gmm | 2 | 0.127 0.873 | 0.952 | 0.82 |
| 1 | gmm_known | 3 | 0.178 0.251 0.571 | 0.844 | 0.31 |
| 1 | otsu_known | 3 | 0.152 0.238 0.610 | 0.213 | 0.03 |
| 2 | gmm | 2 | 0.142 0.858 | 0.946 | 1.3 |
| 2 | gmm_known | 3 | 0.201 0.254 0.545 | 0.849 | 0.3 |
| 2 | otsu_known | 3 | 0.169 0.245 0.586 | 0.203 | 0.03 |
| 3 | gmm | 2 | 0.111 0.889 | 0.955 | 0.74 |
| 3 | gmm_known | 3 | 0.140 0.307 0.554 | 0.838 | 0.31 |
| 3 | otsu_known | 3 | 0.117 0.267 0.616 | 0.256 | 0.03 |
| 4 | gmm | 3 | 0.188 0.435 0.377 | 0.794 | 1.75 |
| 4 | gmm_known | 3 | 0.341 0.278 0.380 | 0.779 | 0.35 |
| 4 | otsu_known | 3 | 0.057 0.213 0.730 | 0.678 | 0.03 |
| 5 | gmm | 3 | 0.063 0.422 0.515 | 0.879 | 1.19 |
| 5 | gmm_known | 3 | 0.105 0.374 0.521 | 0.862 | 0.31 |
| 5 | otsu_known | 3 | 0.081 0.334 0.586 | 0.258 | 0.03 |
| 6 | gmm | 3 | 0.104 0.470 0.426 | 0.873 | 1.16 |
| 6 | gmm_known | 3 | 0.152 0.412 0.436 | 0.876 | 0.36 |
| 6 | otsu_known | 3 | 0.118 0.380 0.503 | 0.229 | 0.09 |
| 7 | gmm | 3 | 0.018 0.033 0.950 | 0.965 | 1.06 |
| 7 | gmm_known | 3 | 0.086 0.292 0.622 | 0.893 | 0.31 |
| 7 | otsu_known | 3 | 0.070 0.253 0.677 | 0.231 | 0.03 |
| 8 | gmm | 2 | 0.064 0.936 | 0.973 | 0.89 |
| 8 | gmm_known | 3 | 0.084 0.384 0.532 | 0.881 | 0.27 |
| 8 | otsu_known | 3 | 0.069 0.342 0.588 | 0.195 | 0.04 |
