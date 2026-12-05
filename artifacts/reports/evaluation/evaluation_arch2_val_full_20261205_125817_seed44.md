# Evaluation: architecture 2 on val

- Generated (UTC): 2026-12-05T15:40:34+00:00
- Code commit: `2c5ab1f09721352e32552d52f861fe01eac09e11`  |  weights: D:\AI_Road_Sign_MLOps_Fresh\runs\kaggle\full_20261205_125817\outputs\outputs\runs\arch2_yolo26s_1class_seed44\weights\best.pt + D:\AI_Road_Sign_MLOps_Fresh\runs\kaggle\full_20261205_125817\outputs\outputs\runs\arch2_convnext_tiny_seed44\best.pt
- Matching: IoU >= 0.5; precision and recall at confidence >= 0.25
- Images: 153  |  seconds per image: 0.7186  |  unclassified small signs: 28

## Non-Reflective (positive class)

- Recall 0.6724 (95% interval 0.5442 to 0.7792) on 58 objects
- Precision 0.75 (95% interval 0.6179 to 0.8477) on 52 predictions
- AP50 0.6551  |  mAP50 over both classes 0.6904

## Where do the errors come from?

- Signs found, whatever the class: recall 0.877, precision 0.8454
- Of the signs found, the class was right 0.8659 of the time (142 of 164)

## Non-Reflective per source family

| family | objects | recall | precision |
|---|---|---|---|
| converted_name | 2 | 0.0 | None |
| d_digits | 35 | 0.8571 | 0.8571 |
| datacluster | 1 | 1.0 | 1.0 |
| digits_only | 3 | 0.0 | 0.0 |
| dscf_camera | 1 | 0.0 | None |
| img_camera | 12 | 0.6667 | 0.7273 |
| other | 3 | 0.0 | None |
| video_frame | 0 | None | None |
| whatsapp | 1 | 0.0 | 0.0 |
