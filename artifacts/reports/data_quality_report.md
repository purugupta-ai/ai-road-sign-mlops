# Data quality report

- Generated (UTC): 2026-12-04T03:51:01+00:00
- Code commit: `dd2bd64178b12ccad8cab7dd9e1029f0993224f3` (working tree changed: False)
- **Verdict: PASS**  (CRITICAL 0, WARNING 7, INFO 44)
- Dataset fingerprint: `ac45ead34c2f2067238febfed7ca1d9825d525d11cf3a5c068b394fb58905db1`
- Checksums re-verified: True

## Issues by check

| check | CRITICAL | WARNING | INFO |
|---|---|---|---|
| alpha_channel | 0 | 0 | 21 |
| exif_transpose_required | 0 | 0 | 6 |
| invalid_exif_orientation | 0 | 0 | 1 |
| large_image | 0 | 0 | 12 |
| possible_duplicate_object | 0 | 7 | 0 |
| small_image | 0 | 0 | 4 |

## Classes

| class | images | objects | kinds |
|---|---|---|---|
| Non-Reflective | 385 | 441 | {'polygon': 441} |
| Reflective | 647 | 871 | {'polygon': 836, 'rectangle': 35} |

Images containing more than one class: 29

## Images

| measure | value |
|---|---|
| images | 1003 |
| formats | {'PNG': 24, 'JPEG': 979} |
| modes | {'RGB': 982, 'RGBA': 21} |
| upright width (min/median/max) | 68 / 640 / 5312 |
| upright height (min/median/max) | 63 / 640 / 4160 |
| megapixels (min/median/max) | 0.004 / 0.41 / 15.872 |
| EXIF rotation needed | 6 |
| annotation frame matches upright image | 1003 of 1003 |
| objects per image | {'1': 779, '2': 171, '3': 31, '4': 15, '5': 5, '6': 1, '7': 1} |

## Object size (box area as a share of the image)

| class | min | p10 | median | p90 | max |
|---|---|---|---|---|---|
| Non-Reflective | 0.0 | 0.002 | 0.418 | 0.802 | 0.997 |
| Reflective | 0.0 | 0.002 | 0.01 | 0.266 | 0.914 |

## Small objects at reference training sizes

| image size | total objects | details |
|---|---|---|
| 416 | 1312 | {'min_side_below_8px': 34, 'min_side_below_4px': 3} |
| 640 | 1312 | {'min_side_below_8px': 8, 'min_side_below_4px': 1} |

## How loose are the derived boxes? (polygon area / box area)

| class | min | p10 | median | p90 |
|---|---|---|---|---|
| Non-Reflective | 0.287 | 0.524 | 0.777 | 0.954 |
| Reflective | 0.325 | 0.534 | 0.785 | 0.948 |

## Other facts

- Derived boxes compared with Roboflow's: 1277 objects, largest difference 0.0009 px, over tolerance: 0
- Boxes clipped to the image edge: 0
- Objects carrying a confidence value: 0
- Rectangle objects with a blank confidence field: 35
