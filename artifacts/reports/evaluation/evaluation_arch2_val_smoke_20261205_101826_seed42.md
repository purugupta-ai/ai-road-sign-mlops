# Evaluation: architecture 2 on val

- Generated (UTC): 2026-12-05T11:41:28+00:00
- Code commit: `76cd019ea69a43ea778d644e9a498f1e883f724a`  |  weights: D:\AI_Road_Sign_MLOps_Fresh\runs\kaggle\smoke_20261205_101826\outputs\outputs\runs\arch2_yolo26s_1class_seed42\weights\best.pt + D:\AI_Road_Sign_MLOps_Fresh\runs\kaggle\smoke_20261205_101826\outputs\outputs\runs\arch2_convnext_tiny_seed42\best.pt
- Matching: IoU >= 0.5; precision and recall at confidence >= 0.25
- Images: 153  |  seconds per image: 1.4932  |  unclassified small signs: 371

## Non-Reflective (positive class)

- Recall 0.1379 (95% interval 0.0716 to 0.2493) on 58 objects
- Precision 0.2857 (95% interval 0.1525 to 0.4706) on 28 predictions
- AP50 0.1897  |  mAP50 over both classes 0.1242

## Where do the errors come from?

- Signs found, whatever the class: recall 0.0749, precision 0.4118
- Of the signs found, the class was right 0.7857 of the time (11 of 14)

## Non-Reflective per source family

| family | objects | recall | precision |
|---|---|---|---|
| converted_name | 2 | 0.0 | 0.0 |
| d_digits | 35 | 0.2 | 0.7 |
| datacluster | 1 | 0.0 | 0.0 |
| digits_only | 3 | 0.0 | 0.0 |
| dscf_camera | 1 | 0.0 | 0.0 |
| img_camera | 12 | 0.0833 | 1.0 |
| other | 3 | 0.0 | 0.0 |
| video_frame | 0 | None | None |
| whatsapp | 1 | 0.0 | 0.0 |
