# Processed dataset

- Generated (UTC): 2026-12-07T04:13:52+00:00
- Code commit: `22e32a005c88cb562567c6fcda594aa29df1db28` (code changed since commit: True)
- Parameters: {'out_dir': 'data/processed', 'jpeg_quality': 95, 'max_side': 2048, 'crop_bars': True, 'min_content_fraction': 0.3, 'min_object_retention': 0.5, 'crop_margin': 0.1, 'bar_threshold': 24, 'min_crop_side_px': 24, 'min_box_side_px': 2.0}
- **Verdict: PASS**

Upright images, black bars cut away where flagged, boxes for the detector (polygons kept in `polygons/`), one crop per object for the classifier. No augmentation is applied here.

## Images and objects per split

| split | images | Reflective objects | Non-Reflective objects | Reflective crops | Non-Reflective crops |
|---|---|---|---|---|---|
| train | 695 | 607 | 321 | 596 | 302 |
| val | 153 | 129 | 58 | 125 | 56 |
| test | 153 | 130 | 58 | 129 | 57 |

## What was changed

- Images with black bars cut away: 173 (of 173 flagged)
- Images scaled down to at most 2048px on the long side: 55
- Objects dropped by the bar cut: 0
- Objects trimmed by the bar cut: 0
- Crops skipped because they are too small: 38

## Padding left after processing (measured on the processed images)

|  | images | still padded |
|---|---|---|
| all | 1001 | 1 |

Of the 173 images flagged as padded, 173 were cut.
- Still padded: qEEcQsi4yByDdLBj30bFLw.jpg (NpnNztU73r1ef6Gs9vGg): 0.0794, letterbox

## Problems

None.
