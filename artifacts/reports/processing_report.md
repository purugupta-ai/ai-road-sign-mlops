# Processed dataset

- Generated (UTC): 2026-12-04T09:26:54+00:00
- Code commit: `ea49286bccd8693c95285e29eabf284a93863ab2` (code changed since commit: True)
- Parameters: {'out_dir': 'data/processed', 'jpeg_quality': 95, 'max_side': 2048, 'crop_bars': True, 'min_content_fraction': 0.3, 'min_object_retention': 0.5, 'crop_margin': 0.1, 'min_crop_side_px': 24, 'min_box_side_px': 2.0}
- **Verdict: PASS**

Upright images, black bars cut away where flagged, boxes for the detector (polygons kept in `polygons/`), one crop per object for the classifier. No augmentation is applied here.

## Images and objects per split

| split | images | Reflective objects | Non-Reflective objects | Reflective crops | Non-Reflective crops |
|---|---|---|---|---|---|
| train | 695 | 607 | 321 | 596 | 302 |
| val | 153 | 129 | 58 | 125 | 56 |
| test | 153 | 130 | 58 | 129 | 57 |

## What was changed

- Images with black bars cut away: 172 (of 173 flagged)
- Images scaled down to at most 2048px on the long side: 55
- Objects dropped by the bar cut: 0
- Objects trimmed by the bar cut: 0
- Crops skipped because they are too small: 38

## Padding left after processing (measured on the processed images)

|  | images | still padded |
|---|---|---|
| all | 1001 | 2 |

Before processing, 174 images were flagged.

## Problems

None.
