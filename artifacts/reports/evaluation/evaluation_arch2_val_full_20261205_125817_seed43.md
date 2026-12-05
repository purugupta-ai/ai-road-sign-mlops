# Evaluation: architecture 2 on val

- Generated (UTC): 2026-12-05T15:37:30+00:00
- Code commit: `2c5ab1f09721352e32552d52f861fe01eac09e11`  |  weights: D:\AI_Road_Sign_MLOps_Fresh\runs\kaggle\full_20261205_125817\outputs\outputs\runs\arch2_yolo26s_1class_seed43\weights\best.pt + D:\AI_Road_Sign_MLOps_Fresh\runs\kaggle\full_20261205_125817\outputs\outputs\runs\arch2_convnext_tiny_seed43\best.pt
- Matching: IoU >= 0.5; precision and recall at confidence >= 0.25
- Images: 153  |  seconds per image: 0.6723  |  unclassified small signs: 30

## Non-Reflective (positive class)

- Recall 0.7414 (95% interval 0.6162 to 0.8365) on 58 objects
- Precision 0.6324 (95% interval 0.5136 to 0.737) on 68 predictions
- AP50 0.6862  |  mAP50 over both classes 0.6937

## Where do the errors come from?

- Signs found, whatever the class: recall 0.893, precision 0.8267
- Of the signs found, the class was right 0.8563 of the time (143 of 167)

## Non-Reflective per source family

| family | objects | recall | precision |
|---|---|---|---|
| converted_name | 2 | 0.0 | 0.0 |
| d_digits | 35 | 0.9714 | 0.7391 |
| datacluster | 1 | 1.0 | 1.0 |
| digits_only | 3 | 0.0 | 0.0 |
| dscf_camera | 1 | 0.0 | None |
| img_camera | 12 | 0.6667 | 0.6667 |
| other | 3 | 0.0 | 0.0 |
| video_frame | 0 | None | None |
| whatsapp | 1 | 0.0 | 0.0 |
