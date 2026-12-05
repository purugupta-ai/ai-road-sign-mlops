# Evaluation: architecture 1 on val

- Generated (UTC): 2026-12-05T11:37:33+00:00
- Code commit: `76cd019ea69a43ea778d644e9a498f1e883f724a`  |  weights: D:\AI_Road_Sign_MLOps_Fresh\runs\kaggle\smoke_20261205_101826\outputs\outputs\runs\arch1_yolo26s_2class_seed42\weights\best.pt
- Matching: IoU >= 0.5; precision and recall at confidence >= 0.25
- Images: 153  |  seconds per image: 0.5513  |  unclassified small signs: 0

## Non-Reflective (positive class)

- Recall 0.4483 (95% interval 0.3275 to 0.5755) on 58 objects
- Precision 0.1733 (95% interval 0.1211 to 0.2419) on 150 predictions
- AP50 0.1463  |  mAP50 over both classes 0.0744

## Where do the errors come from?

- Signs found, whatever the class: recall 0.2513, precision 0.3113
- Of the signs found, the class was right 0.5532 of the time (26 of 47)

## Non-Reflective per source family

| family | objects | recall | precision |
|---|---|---|---|
| converted_name | 2 | 0.5 | 0.0588 |
| d_digits | 35 | 0.4286 | 0.5 |
| datacluster | 1 | 1.0 | 0.3333 |
| digits_only | 3 | 0.0 | 0.0 |
| dscf_camera | 1 | 0.0 | 0.0 |
| img_camera | 12 | 0.5833 | 0.2414 |
| other | 3 | 0.6667 | 0.1333 |
| video_frame | 0 | None | 0.0 |
| whatsapp | 1 | 0.0 | 0.0 |
