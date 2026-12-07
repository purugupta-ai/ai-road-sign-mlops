# Phase 8: comparison of the architectures

- Generated (UTC): 2026-12-06T18:25:26+00:00
- Code commit: `22e32a005c88cb562567c6fcda594aa29df1db28` (changed since commit: True)
- Training run: `tune960_20261206_163631`, seeds [42], detector image size 960 px, compared with the standard models of `full_20261205_125817`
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
| 1: YOLO26s alone (2 classes) | 1 | 0.73 | 0.707 | 0.911 | 0.796 | 0.733 | 0.717 | 0.925 | 0 |
| 2: YOLO26s detector + ConvNeXt-Tiny | 1 | 0.83 | 0.638 | 0.902 | 0.748 | 0.661 | 0.690 | 0.868 | 25 |
| baseline at the standard size: architecture 1, seed 42 | 1 | 0.68 | 0.672 | 0.886 | 0.765 | 0.660 | 0.824 | 0.870 | 0 |
| baseline at the standard size: architecture 2, seed 42 | 1 | 0.76 | 0.672 | 0.848 | 0.750 | 0.641 | 0.775 | 0.876 | 33 |

At the default confidence 0.25: 1: YOLO26s alone (2 classes) recall 0.759, precision 0.710; 2: YOLO26s detector + ConvNeXt-Tiny recall 0.690, precision 0.702; baseline at the standard size: architecture 1, seed 42 recall 0.672, precision 0.709; baseline at the standard size: architecture 2, seed 42 recall 0.672, precision 0.661

### Architecture 1 minus architecture 2 (paired bootstrap over images, 95% interval)

| metric | difference | 95% interval | share of resamples where 1 is better |
|---|---|---|---|
| recall | 0.0693 | -0.0345 to 0.1765 | 0.877 |
| precision | 0.0108 | -0.0892 to 0.1237 | 0.577 |
| f1 | 0.0498 | -0.0326 to 0.1343 | 0.878 |

An interval that contains 0 means the data cannot tell the two apart.

### By object size (size groups fixed from the training labels)

**1: YOLO26s alone (2 classes)**

| size | objects | Non-Reflective objects | found | class right when found | Non-Reflective recall |
|---|---|---|---|---|---|
| small | 66 | 7 | 0.500 | 0.970 | 0.571 |
| medium | 52 | 4 | 0.827 | 0.930 | 0.000 |
| large | 69 | 47 | 0.841 | 0.897 | 0.787 |

**2: YOLO26s detector + ConvNeXt-Tiny**

| size | objects | Non-Reflective objects | found | class right when found | Non-Reflective recall |
|---|---|---|---|---|---|
| small | 66 | 7 | 0.439 | 0.897 | 0.286 |
| medium | 52 | 4 | 0.788 | 0.902 | 0.000 |
| large | 69 | 47 | 0.855 | 0.831 | 0.745 |

**baseline at the standard size: architecture 1, seed 42**

| size | objects | Non-Reflective objects | found | class right when found | Non-Reflective recall |
|---|---|---|---|---|---|
| small | 66 | 7 | 0.621 | 0.927 | 0.429 |
| medium | 52 | 4 | 0.904 | 0.915 | 0.000 |
| large | 69 | 47 | 0.957 | 0.803 | 0.766 |

**baseline at the standard size: architecture 2, seed 42**

| size | objects | Non-Reflective objects | found | class right when found | Non-Reflective recall |
|---|---|---|---|---|---|
| small | 66 | 7 | 0.530 | 0.914 | 0.286 |
| medium | 52 | 4 | 0.885 | 0.913 | 0.000 |
| large | 69 | 47 | 0.927 | 0.828 | 0.787 |

### By source family

**1: YOLO26s alone (2 classes)**

| family | Non-Reflective objects | recall | precision |
|---|---|---|---|
| converted_name | 2 | 0.500 | 1.000 |
| d_digits | 35 | 0.886 | 0.969 |
| datacluster | 1 | 0.000 | - |
| digits_only | 3 | 0.000 | - |
| dscf_camera | 1 | 0.000 | 0.000 |
| img_camera | 12 | 0.750 | 0.900 |
| other | 3 | 0.000 | - |
| video_frame | 0 | - | - |
| whatsapp | 1 | 0.000 | 0.000 |

**2: YOLO26s detector + ConvNeXt-Tiny**

| family | Non-Reflective objects | recall | precision |
|---|---|---|---|
| converted_name | 2 | 0.000 | - |
| d_digits | 35 | 0.829 | 1.000 |
| datacluster | 1 | 1.000 | 1.000 |
| digits_only | 3 | 0.000 | 0.000 |
| dscf_camera | 1 | 0.000 | - |
| img_camera | 12 | 0.583 | 0.875 |
| other | 3 | 0.000 | - |
| video_frame | 0 | - | - |
| whatsapp | 1 | 0.000 | 0.000 |

**baseline at the standard size: architecture 1, seed 42**

| family | Non-Reflective objects | recall | precision |
|---|---|---|---|
| converted_name | 2 | 0.000 | - |
| d_digits | 35 | 0.857 | 0.909 |
| datacluster | 1 | 0.000 | - |
| digits_only | 3 | 0.000 | 0.000 |
| dscf_camera | 1 | 0.000 | - |
| img_camera | 12 | 0.750 | 0.900 |
| other | 3 | 0.000 | - |
| video_frame | 0 | - | - |
| whatsapp | 1 | 0.000 | - |

**baseline at the standard size: architecture 2, seed 42**

| family | Non-Reflective objects | recall | precision |
|---|---|---|---|
| converted_name | 2 | 0.000 | - |
| d_digits | 35 | 0.857 | 0.909 |
| datacluster | 1 | 1.000 | 1.000 |
| digits_only | 3 | 0.000 | 0.000 |
| dscf_camera | 1 | 0.000 | - |
| img_camera | 12 | 0.667 | 0.889 |
| other | 3 | 0.000 | - |
| video_frame | 0 | - | - |
| whatsapp | 1 | 0.000 | 0.000 |

## Shortcut baselines on the same split (objects already boxed, so not directly comparable)

| baseline | balanced accuracy | recall | precision |
|---|---|---|---|
| majority class | 0.5 | 0.0 | None |
| source family | 0.7552 | 0.6034 | 0.7447 |
| box area | 0.8268 | 0.7931 | 0.7188 |
| source family + box area | 0.8268 | 0.7931 | 0.7188 |
