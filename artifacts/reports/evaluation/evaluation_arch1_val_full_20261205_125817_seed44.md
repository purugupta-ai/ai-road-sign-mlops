# Evaluation: architecture 1 on val

- Generated (UTC): 2026-12-05T15:38:40+00:00
- Code commit: `2c5ab1f09721352e32552d52f861fe01eac09e11`  |  weights: D:\AI_Road_Sign_MLOps_Fresh\runs\kaggle\full_20261205_125817\outputs\outputs\runs\arch1_yolo26s_2class_seed44\weights\best.pt
- Matching: IoU >= 0.5; precision and recall at confidence >= 0.25
- Images: 153  |  seconds per image: 0.4308  |  unclassified small signs: 0

## Non-Reflective (positive class)

- Recall 0.7759 (95% interval 0.6534 to 0.8641) on 58 objects
- Precision 0.7377 (95% interval 0.6156 to 0.8316) on 61 predictions
- AP50 0.7264  |  mAP50 over both classes 0.7509

## Where do the errors come from?

- Signs found, whatever the class: recall 0.8984, precision 0.7706
- Of the signs found, the class was right 0.875 of the time (147 of 168)

## Non-Reflective per source family

| family | objects | recall | precision |
|---|---|---|---|
| converted_name | 2 | 0.5 | 0.3333 |
| d_digits | 35 | 0.9714 | 0.85 |
| datacluster | 1 | 0.0 | None |
| digits_only | 3 | 0.0 | 0.0 |
| dscf_camera | 1 | 0.0 | 0.0 |
| img_camera | 12 | 0.75 | 0.75 |
| other | 3 | 0.3333 | 1.0 |
| video_frame | 0 | None | None |
| whatsapp | 1 | 0.0 | None |
