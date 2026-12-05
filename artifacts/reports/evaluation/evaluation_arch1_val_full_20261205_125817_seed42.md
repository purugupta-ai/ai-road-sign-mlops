# Evaluation: architecture 1 on val

- Generated (UTC): 2026-12-05T15:32:42+00:00
- Code commit: `2c5ab1f09721352e32552d52f861fe01eac09e11`  |  weights: D:\AI_Road_Sign_MLOps_Fresh\runs\kaggle\full_20261205_125817\outputs\outputs\runs\arch1_yolo26s_2class_seed42\weights\best.pt
- Matching: IoU >= 0.5; precision and recall at confidence >= 0.25
- Images: 153  |  seconds per image: 0.5103  |  unclassified small signs: 0

## Non-Reflective (positive class)

- Recall 0.6724 (95% interval 0.5442 to 0.7792) on 58 objects
- Precision 0.7091 (95% interval 0.5786 to 0.8123) on 55 predictions
- AP50 0.66  |  mAP50 over both classes 0.7097

## Where do the errors come from?

- Signs found, whatever the class: recall 0.9144, precision 0.7738
- Of the signs found, the class was right 0.8772 of the time (150 of 171)

## Non-Reflective per source family

| family | objects | recall | precision |
|---|---|---|---|
| converted_name | 2 | 0.0 | 0.0 |
| d_digits | 35 | 0.8571 | 0.8571 |
| datacluster | 1 | 0.0 | None |
| digits_only | 3 | 0.0 | 0.0 |
| dscf_camera | 1 | 0.0 | 0.0 |
| img_camera | 12 | 0.75 | 0.8182 |
| other | 3 | 0.0 | None |
| video_frame | 0 | None | None |
| whatsapp | 1 | 0.0 | None |
