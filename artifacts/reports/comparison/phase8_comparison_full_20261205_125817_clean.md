# Phase 8: comparison of the architectures

- Generated (UTC): 2026-12-06T05:31:37+00:00
- Code commit: `1cc41ecf7925080709414499ce32d37c003a3367` (changed since commit: True)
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

## Test split (the headline result)

### Non-Reflective: mean ± std over seeds, at each model's own confidence threshold

| model | models | threshold | recall | precision | F1 | AP50 | signs found | class right when found | unclassified small |
|---|---|---|---|---|---|---|---|---|---|
| 1: YOLO26s alone (2 classes) | 3 | 0.64 ± 0.14 | 0.714 | 0.684 ± 0.052 | 0.698 ± 0.028 | 0.738 ± 0.148 | 0.747 ± 0.061 | 0.842 ± 0.041 | 0 |
| 2: YOLO26s detector + ConvNeXt-Tiny | 3 | 0.68 ± 0.11 | 0.809 ± 0.082 | 0.952 ± 0.083 | 0.871 ± 0.046 | 0.894 ± 0.064 | 0.720 | 0.944 | 17 ± 3 |
| legacy_single | 1 | 0.50 | 0.857 | 0.600 | 0.706 | 0.718 | 0.800 | 0.800 | 0 |
| legacy_two_stage | 1 | 0.31 | 0.571 | 1.000 | 0.727 | 0.571 | 0.880 | 0.909 | 6 |

At the default confidence 0.25: 1: YOLO26s alone (2 classes) recall 0.857 ± 0.143, precision 0.642 ± 0.052; 2: YOLO26s detector + ConvNeXt-Tiny recall 0.905 ± 0.083, precision 0.852 ± 0.150; legacy_single recall 0.857, precision 0.600; legacy_two_stage recall 0.571, precision 1.000

### Architecture 1 minus architecture 2 (paired bootstrap over images, 95% interval)

| metric | difference | 95% interval | share of resamples where 1 is better |
|---|---|---|---|
| recall | -0.1011 | -0.4444 to 0.1333 | 0.235 |
| precision | -0.2633 | -0.6 to 0.0 | 0.0 |
| f1 | -0.1802 | -0.4817 to 0.037 | 0.053 |

An interval that contains 0 means the data cannot tell the two apart.

### By object size (size groups fixed from the training labels)

**1: YOLO26s alone (2 classes)**

| size | objects | Non-Reflective objects | found | class right when found | Non-Reflective recall |
|---|---|---|---|---|---|
| small | 5 | 1 | 0.333 ± 0.116 | 0.833 ± 0.289 | 0.000 |
| medium | 10 | 0 | 0.800 | 1.000 | - |
| large | 10 | 6 | 0.900 ± 0.100 | 0.709 ± 0.096 | 0.833 |

**2: YOLO26s detector + ConvNeXt-Tiny**

| size | objects | Non-Reflective objects | found | class right when found | Non-Reflective recall |
|---|---|---|---|---|---|
| small | 5 | 1 | 0.467 ± 0.116 | 1.000 | 1.000 |
| medium | 10 | 0 | 0.767 ± 0.116 | 1.000 | - |
| large | 10 | 6 | 0.800 ± 0.100 | 0.874 ± 0.016 | 0.778 ± 0.096 |

**legacy_single**

| size | objects | Non-Reflective objects | found | class right when found | Non-Reflective recall |
|---|---|---|---|---|---|
| small | 5 | 1 | 0.200 | 1.000 | 0.000 |
| medium | 10 | 0 | 0.900 | 1.000 | - |
| large | 10 | 6 | 1.000 | 0.600 | 1.000 |

**legacy_two_stage**

| size | objects | Non-Reflective objects | found | class right when found | Non-Reflective recall |
|---|---|---|---|---|---|
| small | 5 | 1 | 0.600 | 1.000 | 0.000 |
| medium | 10 | 0 | 0.900 | 1.000 | - |
| large | 10 | 6 | 1.000 | 0.800 | 0.667 |

### By source family

**1: YOLO26s alone (2 classes)**

| family | Non-Reflective objects | recall | precision |
|---|---|---|---|
| converted_name | 0 | - | - |
| d_digits | 4 | 1.000 | 0.800 |
| digits_only | 0 | - | - |
| gtsrb_like | 0 | - | - |
| img_camera | 2 | 0.500 | 0.500 |
| other | 1 | 0.000 | 0.000 |
| whatsapp | 0 | - | - |

**2: YOLO26s detector + ConvNeXt-Tiny**

| family | Non-Reflective objects | recall | precision |
|---|---|---|---|
| converted_name | 0 | - | - |
| d_digits | 4 | 0.917 ± 0.144 | 1.000 |
| digits_only | 0 | - | - |
| gtsrb_like | 0 | - | - |
| img_camera | 2 | 0.500 | 1.000 |
| other | 1 | 1.000 | 0.833 ± 0.289 |
| whatsapp | 0 | - | - |

**legacy_single**

| family | Non-Reflective objects | recall | precision |
|---|---|---|---|
| converted_name | 0 | - | - |
| d_digits | 4 | 1.000 | 0.800 |
| digits_only | 0 | - | - |
| gtsrb_like | 0 | - | 0.000 |
| img_camera | 2 | 1.000 | 0.667 |
| other | 1 | 0.000 | 0.000 |
| whatsapp | 0 | - | - |

**legacy_two_stage**

| family | Non-Reflective objects | recall | precision |
|---|---|---|---|
| converted_name | 0 | - | - |
| d_digits | 4 | 0.750 | 1.000 |
| digits_only | 0 | - | - |
| gtsrb_like | 0 | - | - |
| img_camera | 2 | 0.500 | 1.000 |
| other | 1 | 0.000 | - |
| whatsapp | 0 | - | - |

## Validation split (where the thresholds were chosen)

### Non-Reflective: mean ± std over seeds, at each model's own confidence threshold

| model | models | threshold | recall | precision | F1 | AP50 | signs found | class right when found | unclassified small |
|---|---|---|---|---|---|---|---|---|---|
| 1: YOLO26s alone (2 classes) | 3 | 0.64 ± 0.14 | 0.818 | 1.000 | 0.900 | 0.818 | 0.745 ± 0.090 | 0.920 ± 0.010 | 0 |
| 2: YOLO26s detector + ConvNeXt-Tiny | 3 | 0.68 ± 0.11 | 0.758 ± 0.052 | 0.930 ± 0.061 | 0.833 ± 0.030 | 0.745 ± 0.049 | 0.627 ± 0.111 | 0.924 ± 0.015 | 30 ± 3 |
| legacy_single | 1 | 0.50 | 0.818 | 1.000 | 0.900 | 0.818 | 0.735 | 0.920 | 0 |
| legacy_two_stage | 1 | 0.31 | 0.727 | 1.000 | 0.842 | 0.727 | 0.647 | 0.909 | 15 |

At the default confidence 0.25: 1: YOLO26s alone (2 classes) recall 0.818, precision 0.967 ± 0.058; 2: YOLO26s detector + ConvNeXt-Tiny recall 0.758 ± 0.052, precision 0.843 ± 0.080; legacy_single recall 0.818, precision 1.000; legacy_two_stage recall 0.727, precision 1.000

### Architecture 1 minus architecture 2 (paired bootstrap over images, 95% interval)

| metric | difference | 95% interval | share of resamples where 1 is better |
|---|---|---|---|
| recall | 0.0598 | 0.0 to 0.1905 | 0.637 |
| precision | 0.0711 | 0.0 to 0.2361 | 0.636 |
| f1 | 0.0695 | 0.0 to 0.1846 | 0.87 |

An interval that contains 0 means the data cannot tell the two apart.

### By object size (size groups fixed from the training labels)

**1: YOLO26s alone (2 classes)**

| size | objects | Non-Reflective objects | found | class right when found | Non-Reflective recall |
|---|---|---|---|---|---|
| small | 16 | 1 | 0.542 ± 0.157 | 0.877 ± 0.039 | 0.000 |
| medium | 6 | 1 | 0.778 ± 0.096 | 0.783 ± 0.029 | 0.000 |
| large | 12 | 9 | 1.000 | 1.000 | 1.000 |

**2: YOLO26s detector + ConvNeXt-Tiny**

| size | objects | Non-Reflective objects | found | class right when found | Non-Reflective recall |
|---|---|---|---|---|---|
| small | 16 | 1 | 0.333 ± 0.130 | 1.000 | 0.000 |
| medium | 6 | 1 | 0.833 ± 0.167 | 0.794 ± 0.042 | 0.000 |
| large | 12 | 9 | 0.917 ± 0.083 | 0.942 ± 0.050 | 0.926 ± 0.064 |

**legacy_single**

| size | objects | Non-Reflective objects | found | class right when found | Non-Reflective recall |
|---|---|---|---|---|---|
| small | 16 | 1 | 0.438 | 0.857 | 0.000 |
| medium | 6 | 1 | 1.000 | 0.833 | 0.000 |
| large | 12 | 9 | 1.000 | 1.000 | 1.000 |

**legacy_two_stage**

| size | objects | Non-Reflective objects | found | class right when found | Non-Reflective recall |
|---|---|---|---|---|---|
| small | 16 | 1 | 0.250 | 1.000 | 0.000 |
| medium | 6 | 1 | 1.000 | 0.833 | 0.000 |
| large | 12 | 9 | 1.000 | 0.917 | 0.889 |

### By source family

**1: YOLO26s alone (2 classes)**

| family | Non-Reflective objects | recall | precision |
|---|---|---|---|
| converted_name | 0 | - | - |
| d_digits | 9 | 1.000 | 1.000 |
| digits_only | 0 | - | - |
| dscf_camera | 1 | 0.000 | - |
| img_camera | 1 | 0.000 | - |
| other | 0 | - | - |
| whatsapp | 0 | - | - |

**2: YOLO26s detector + ConvNeXt-Tiny**

| family | Non-Reflective objects | recall | precision |
|---|---|---|---|
| converted_name | 0 | - | - |
| d_digits | 9 | 0.926 ± 0.064 | 1.000 |
| digits_only | 0 | - | - |
| dscf_camera | 1 | 0.000 | - |
| img_camera | 1 | 0.000 | - |
| other | 0 | - | - |
| whatsapp | 0 | - | 0.000 |

**legacy_single**

| family | Non-Reflective objects | recall | precision |
|---|---|---|---|
| converted_name | 0 | - | - |
| d_digits | 9 | 1.000 | 1.000 |
| digits_only | 0 | - | - |
| dscf_camera | 1 | 0.000 | - |
| img_camera | 1 | 0.000 | - |
| other | 0 | - | - |
| whatsapp | 0 | - | - |

**legacy_two_stage**

| family | Non-Reflective objects | recall | precision |
|---|---|---|---|
| converted_name | 0 | - | - |
| d_digits | 9 | 0.889 | 1.000 |
| digits_only | 0 | - | - |
| dscf_camera | 1 | 0.000 | - |
| img_camera | 1 | 0.000 | - |
| other | 0 | - | - |
| whatsapp | 0 | - | - |

## Shortcut baselines on the same split (objects already boxed, so not directly comparable)

| baseline | balanced accuracy | recall | precision |
|---|---|---|---|
| majority class | 0.5 | 0.0 | None |
| source family | 0.7604 | 0.6207 | 0.7347 |
| box area | 0.8359 | 0.8103 | 0.7231 |
| source family + box area | 0.8244 | 0.8103 | 0.6912 |
