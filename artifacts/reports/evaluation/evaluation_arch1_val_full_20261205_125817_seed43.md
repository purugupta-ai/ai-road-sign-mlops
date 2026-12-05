# Evaluation: architecture 1 on val

- Generated (UTC): 2026-12-05T15:35:44+00:00
- Code commit: `2c5ab1f09721352e32552d52f861fe01eac09e11`  |  weights: D:\AI_Road_Sign_MLOps_Fresh\runs\kaggle\full_20261205_125817\outputs\outputs\runs\arch1_yolo26s_2class_seed43\weights\best.pt
- Matching: IoU >= 0.5; precision and recall at confidence >= 0.25
- Images: 153  |  seconds per image: 0.4016  |  unclassified small signs: 0

## Non-Reflective (positive class)

- Recall 0.7586 (95% interval 0.6347 to 0.8504) on 58 objects
- Precision 0.7097 (95% interval 0.5871 to 0.8078) on 62 predictions
- AP50 0.7234  |  mAP50 over both classes 0.7499

## Where do the errors come from?

- Signs found, whatever the class: recall 0.8984, precision 0.7887
- Of the signs found, the class was right 0.8869 of the time (149 of 168)

## Non-Reflective per source family

| family | objects | recall | precision |
|---|---|---|---|
| converted_name | 2 | 0.0 | 0.0 |
| d_digits | 35 | 0.9714 | 0.8095 |
| datacluster | 1 | 0.0 | None |
| digits_only | 3 | 0.0 | 0.0 |
| dscf_camera | 1 | 0.0 | 0.0 |
| img_camera | 12 | 0.8333 | 0.8333 |
| other | 3 | 0.0 | 0.0 |
| video_frame | 0 | None | None |
| whatsapp | 1 | 0.0 | None |
