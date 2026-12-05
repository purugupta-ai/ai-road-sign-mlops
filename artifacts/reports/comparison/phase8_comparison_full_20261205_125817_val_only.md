# Phase 8: comparison of the architectures

- Generated (UTC): 2026-12-05T18:07:19+00:00
- Code commit: `1a992206300c7a03c1c827883247267523b13149` (changed since commit: True)
- Training run: `full_20261205_125817`, seeds [42, 43, 44]
- Positive class: Non-Reflective

## Fairness and limits

- Both architectures and every legacy model are scored on the same images with the same matching rule and the same prediction limits.
- The operating confidence of each model was chosen on the validation split and not changed for the test split. The test split was scored once per set of weights.
- The positive-class test set is small (58 objects), so every recall has an interval of roughly ±10 points. Differences smaller than that are not evidence.
- One source family (d_digits) holds most positive test objects, and video_frame and gtsrb images are absent from validation and test. Results say little about those sources.
- Legacy models were trained on older data. Images that were in their training data may be in this test set; that cannot be checked without their image list, and it would favour the legacy models.
- Models read the processed images (upright, black bars cut). The legacy models were trained on unprocessed images, which may disadvantage or advantage them.
- Validation scores of the ConvNeXt classifier are slightly optimistic because the best epoch was picked on validation; the test numbers are not affected.

- Size group edges (share of image area, train terciles): 0.00674 and 0.05759

## Validation split (where the thresholds were chosen)

### Non-Reflective: mean ± std over seeds, at each model's own confidence threshold

| model | models | threshold | recall | precision | F1 | AP50 | signs found | class right when found | unclassified small |
|---|---|---|---|---|---|---|---|---|---|
| 1: YOLO26s alone (2 classes) | 3 | 0.64 ± 0.14 | 0.718 ± 0.053 | 0.848 ± 0.042 | 0.776 ± 0.013 | 0.703 ± 0.037 | 0.820 ± 0.043 | 0.885 ± 0.017 | 0 |
| 2: YOLO26s detector + ConvNeXt-Tiny | 3 | 0.68 ± 0.11 | 0.678 ± 0.010 | 0.830 ± 0.068 | 0.745 ± 0.022 | 0.661 ± 0.023 | 0.775 ± 0.016 | 0.874 ± 0.008 | 30 ± 3 |
| legacy_single | 1 | 0.50 | 0.914 | 1.000 | 0.955 | 0.914 | 0.898 | 0.982 | 0 |
| legacy_two_stage | 1 | 0.31 | 0.828 | 0.960 | 0.889 | 0.824 | 0.850 | 0.956 | 15 |

At the default confidence 0.25: 1: YOLO26s alone (2 classes) recall 0.736 ± 0.055, precision 0.719 ± 0.016; 2: YOLO26s detector + ConvNeXt-Tiny recall 0.695 ± 0.040, precision 0.681 ± 0.061; legacy_single recall 0.914, precision 0.946; legacy_two_stage recall 0.828, precision 0.941

### Architecture 1 minus architecture 2 (paired bootstrap over images, 95% interval)

| metric | difference | 95% interval | share of resamples where 1 is better |
|---|---|---|---|
| recall | 0.0399 | -0.0287 to 0.1053 | 0.868 |
| precision | 0.0184 | -0.0392 to 0.0794 | 0.738 |
| f1 | 0.0307 | -0.0208 to 0.0824 | 0.885 |

An interval that contains 0 means the data cannot tell the two apart.

### By object size (size groups fixed from the training labels)

**1: YOLO26s alone (2 classes)**

| size | objects | Non-Reflective objects | found | class right when found | Non-Reflective recall |
|---|---|---|---|---|---|
| small | 66 | 7 | 0.631 ± 0.076 | 0.929 ± 0.016 | 0.429 |
| medium | 52 | 4 | 0.897 ± 0.011 | 0.914 ± 0.001 | 0.000 |
| large | 69 | 47 | 0.942 ± 0.038 | 0.837 ± 0.034 | 0.823 ± 0.065 |

**2: YOLO26s detector + ConvNeXt-Tiny**

| size | objects | Non-Reflective objects | found | class right when found | Non-Reflective recall |
|---|---|---|---|---|---|
| small | 66 | 7 | 0.540 ± 0.018 | 0.943 ± 0.029 | 0.238 ± 0.082 |
| medium | 52 | 4 | 0.897 ± 0.022 | 0.900 ± 0.011 | 0.000 |
| large | 69 | 47 | 0.908 ± 0.022 | 0.814 ± 0.032 | 0.801 ± 0.025 |

**legacy_single**

| size | objects | Non-Reflective objects | found | class right when found | Non-Reflective recall |
|---|---|---|---|---|---|
| small | 66 | 7 | 0.758 | 0.960 | 0.429 |
| medium | 52 | 4 | 0.962 | 0.980 | 0.750 |
| large | 69 | 47 | 0.986 | 1.000 | 1.000 |

**legacy_two_stage**

| size | objects | Non-Reflective objects | found | class right when found | Non-Reflective recall |
|---|---|---|---|---|---|
| small | 66 | 7 | 0.636 | 0.976 | 0.286 |
| medium | 52 | 4 | 0.942 | 0.959 | 0.500 |
| large | 69 | 47 | 0.986 | 0.941 | 0.936 |

### By source family

**1: YOLO26s alone (2 classes)**

| family | Non-Reflective objects | recall | precision |
|---|---|---|---|
| converted_name | 2 | 0.167 ± 0.289 | 0.500 |
| d_digits | 35 | 0.914 ± 0.057 | 0.882 ± 0.024 |
| datacluster | 1 | 0.000 | - |
| digits_only | 3 | 0.000 | 0.000 |
| dscf_camera | 1 | 0.000 | 0.000 |
| img_camera | 12 | 0.750 | 0.873 ± 0.047 |
| other | 3 | 0.111 ± 0.192 | 1.000 |
| video_frame | 0 | - | - |
| whatsapp | 1 | 0.000 | - |

**2: YOLO26s detector + ConvNeXt-Tiny**

| family | Non-Reflective objects | recall | precision |
|---|---|---|---|
| converted_name | 2 | 0.000 | - |
| d_digits | 35 | 0.876 ± 0.033 | 0.899 ± 0.074 |
| datacluster | 1 | 1.000 | 1.000 |
| digits_only | 3 | 0.000 | 0.000 |
| dscf_camera | 1 | 0.000 | - |
| img_camera | 12 | 0.639 ± 0.048 | 0.796 ± 0.095 |
| other | 3 | 0.000 | - |
| video_frame | 0 | - | - |
| whatsapp | 1 | 0.000 | 0.000 |

**legacy_single**

| family | Non-Reflective objects | recall | precision |
|---|---|---|---|
| converted_name | 2 | 1.000 | 1.000 |
| d_digits | 35 | 1.000 | 1.000 |
| datacluster | 1 | 1.000 | 1.000 |
| digits_only | 3 | 0.333 | 1.000 |
| dscf_camera | 1 | 0.000 | - |
| img_camera | 12 | 0.917 | 1.000 |
| other | 3 | 0.667 | 1.000 |
| video_frame | 0 | - | - |
| whatsapp | 1 | 1.000 | 1.000 |

**legacy_two_stage**

| family | Non-Reflective objects | recall | precision |
|---|---|---|---|
| converted_name | 2 | 0.000 | - |
| d_digits | 35 | 0.943 | 1.000 |
| datacluster | 1 | 1.000 | 0.500 |
| digits_only | 3 | 0.333 | 1.000 |
| dscf_camera | 1 | 0.000 | - |
| img_camera | 12 | 0.833 | 0.909 |
| other | 3 | 0.667 | 1.000 |
| video_frame | 0 | - | - |
| whatsapp | 1 | 1.000 | 1.000 |

## Shortcut baselines on the same split (objects already boxed, so not directly comparable)

| baseline | balanced accuracy | recall | precision |
|---|---|---|---|
| majority class | 0.5 | 0.0 | None |
| source family | 0.7552 | 0.6034 | 0.7447 |
| box area | 0.8268 | 0.7931 | 0.7188 |
| source family + box area | 0.8268 | 0.7931 | 0.7188 |
