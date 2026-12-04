# Letterbox (black bar) report

- Generated (UTC): 2026-12-04T03:51:46+00:00
- Code commit: `dd2bd64178b12ccad8cab7dd9e1029f0993224f3` (working tree changed: False)
- Parameters: {'thumb_max_side': 160, 'black_max_value': 12, 'min_pad_fraction': 0.03}

Only black padding is measured. A very dark night photo can be flagged by mistake.

Images measured: 1003, flagged: 174, kinds: {'letterbox': 102, 'pillarbox': 70, 'both': 2}, entirely dark: 0

## Objects in padded images, per class

| class | objects | in padded images | share |
|---|---|---|---|
| Reflective | 866 | 59 | 0.068 |
| Non-Reflective | 437 | 149 | 0.341 |

## By source family (guessed from file names)

| family | objects | in padded images | share |
|---|---|---|---|
| digits_only | 338 | 0 | 0.0 |
| d_digits | 317 | 202 | 0.637 |
| img_camera | 188 | 2 | 0.011 |
| other | 144 | 2 | 0.014 |
| converted_name | 105 | 0 | 0.0 |
| whatsapp | 91 | 0 | 0.0 |
| dscf_camera | 44 | 0 | 0.0 |
| video_frame | 42 | 2 | 0.048 |
| datacluster | 31 | 0 | 0.0 |
| gtsrb_like | 3 | 0 | 0.0 |

## How well does the padding flag alone predict the class? (in-sample, optimistic)

| feature | accuracy | balanced accuracy | recall per class |
|---|---|---|---|
| no information | 0.6646 | 0.5 | {'Non-Reflective': 0.0, 'Reflective': 1.0} |
| padding flag | 0.7337 | 0.6364 | {'Non-Reflective': 0.341, 'Reflective': 0.9319} |
| source family + padding flag | 0.8035 | 0.757 | {'Non-Reflective': 0.6156, 'Reflective': 0.8984} |

## Most padded images (to check by eye with the show tool)

- d1699.jpg (BWj3vEbdUsMttKr1Cnzq): pad 0.5687, letterbox
- d1564.jpg (CVn9wTVLxmnacj4IRsg3): pad 0.5625, letterbox
- d1924.jpg (OvpsVq4hEoKFvi5eMugI): pad 0.525, letterbox
- d1985.jpg (1gsjtNmMGagN94HedWo1): pad 0.4875, letterbox
- d1987.jpg (aMg4jY5baknk19dJ53UI): pad 0.4625, letterbox
- d1163.jpg (khYCziUn6vnB85CDPClW): pad 0.45, letterbox
- d0939.jpg (emJ6XFUhDf8Qyr9kb76A): pad 0.4375, letterbox
- d1902.jpg (gbCRczHH8kPuLj8DMKWT): pad 0.4375, letterbox
