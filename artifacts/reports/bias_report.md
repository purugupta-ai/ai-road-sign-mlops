# Bias and shortcut report

- Generated (UTC): 2026-12-04T03:51:47+00:00
- Code commit: `dd2bd64178b12ccad8cab7dd9e1029f0993224f3` (working tree changed: False)
- Objects analysed: 1303  |  positive class: Non-Reflective

Source families are guessed from file names. The shortcut scores below are measured on the same data (in-sample), so they are optimistic: they show how much a shortcut COULD help, not what a model would score. 'Many cells' means a feature has many values, which also inflates the score.

## How well does one feature alone predict the class?

| feature | cells | accuracy | balanced accuracy | recall per class |
|---|---|---|---|---|
| no information (majority class) | 1 | 0.6646 | 0.5 | {'Non-Reflective': 0.0, 'Reflective': 1.0} |
| source_family | 10 | 0.802 | 0.7558 | {'Non-Reflective': 0.6156, 'Reflective': 0.8961} |
| image_size_bucket | 4 | 0.6646 | 0.5 | {'Non-Reflective': 0.0, 'Reflective': 1.0} |
| file_format | 2 | 0.6646 | 0.5 | {'Non-Reflective': 0.0, 'Reflective': 1.0} |
| box_area_bin | 4 | 0.8066 | 0.7786 | {'Non-Reflective': 0.6934, 'Reflective': 0.8637} |
| source_family+box_area_bin | 32 | 0.8258 | 0.8123 | {'Non-Reflective': 0.7712, 'Reflective': 0.8533} |

## By source_family

| source_family | objects | Reflective objects | Non-Reflective objects | share Non-Reflective | Reflective median area | Non-Reflective median area |
|---|---|---|---|---|---|---|
| digits_only | 338 | 316 | 22 | 0.065 | 0.0082 | 0.0029 |
| d_digits | 317 | 70 | 247 | 0.779 | 0.4077 | 0.5756 |
| img_camera | 188 | 102 | 86 | 0.457 | 0.0313 | 0.3976 |
| other | 144 | 125 | 19 | 0.132 | 0.0036 | 0.0029 |
| converted_name | 105 | 88 | 17 | 0.162 | 0.0057 | 0.02 |
| whatsapp | 91 | 85 | 6 | 0.066 | 0.012 | 0.0109 |
| dscf_camera | 44 | 33 | 11 | 0.25 | 0.0054 | 0.0022 |
| video_frame | 42 | 20 | 22 | 0.524 | 0.006 | 0.0028 |
| datacluster | 31 | 25 | 6 | 0.194 | 0.0214 | 0.0209 |
| gtsrb_like | 3 | 2 | 1 | 0.333 | 0.5773 | 0.6412 |

## By image_size_bucket

| image_size_bucket | objects | Reflective objects | Non-Reflective objects | share Non-Reflective | Reflective median area | Non-Reflective median area |
|---|---|---|---|---|---|---|
| exactly_640x640 | 960 | 551 | 409 | 0.426 | 0.0136 | 0.4797 |
| >=1MP | 269 | 247 | 22 | 0.082 | 0.0064 | 0.0024 |
| 0.2-1MP | 69 | 64 | 5 | 0.072 | 0.0021 | 0.002 |
| <0.2MP | 5 | 4 | 1 | 0.2 | 0.5951 | 0.6412 |

## By file_format

| file_format | objects | Reflective objects | Non-Reflective objects | share Non-Reflective | Reflective median area | Non-Reflective median area |
|---|---|---|---|---|---|---|
| JPEG | 1263 | 833 | 430 | 0.34 | 0.0102 | 0.4339 |
| PNG | 40 | 33 | 7 | 0.175 | 0.0013 | 0.002 |

## By box_area_bin

| box_area_bin | objects | Reflective objects | Non-Reflective objects | share Non-Reflective | Reflective median area | Non-Reflective median area |
|---|---|---|---|---|---|---|
| <0.02 | 741 | 631 | 110 | 0.148 | 0.0061 | 0.0029 |
| >=0.3 | 334 | 83 | 251 | 0.751 | 0.5877 | 0.6506 |
| 0.02-0.1 | 141 | 117 | 24 | 0.17 | 0.0304 | 0.0502 |
| 0.1-0.3 | 87 | 35 | 52 | 0.598 | 0.1696 | 0.202 |
