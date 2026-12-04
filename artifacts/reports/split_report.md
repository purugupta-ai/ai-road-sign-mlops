# Train / validation / test split

- Generated (UTC): 2026-12-04T09:45:45+00:00
- Code commit: `508048155cefb3d1d48a5f891c848b511a037ce5` (code changed since commit: True)
- Seed 42, grouping threshold 32 bits
- Split fingerprint: `900a9efd5d8b340c690273b1ab75a9ba8804a21d06cded1b92fcf73a152bd951`
- Raw data fingerprint: `ac45ead34c2f2067238febfed7ca1d9825d525d11cf3a5c068b394fb58905db1`
- **Verdict: PASS**

The unit of the split is a group of look-alike images (and frames of one video). Images on the label review list can only be in train. Excluded images are not used anywhere.

Frozen split: 1001 images kept their earlier split, 0 are new (assigned: {}).

## Images and groups

| split | images | share | target | groups |
|---|---|---|---|---|
| train | 695 | 69.4% | 70% | 634 |
| val | 153 | 15.3% | 15% | 153 |
| test | 153 | 15.3% | 15% | 153 |

## Reflective

| split | objects | share of objects | images containing it |
|---|---|---|---|
| train | 607 | 70.1% | 457 |
| val | 129 | 14.9% | 95 |
| test | 130 | 15.0% | 95 |

## Non-Reflective

| split | objects | share of objects | images containing it |
|---|---|---|---|
| train | 321 | 73.5% | 267 |
| val | 58 | 13.3% | 58 |
| test | 58 | 13.3% | 58 |

## How precise can a Non-Reflective measurement be?

Approximate 95 percent half-width of a recall or precision value near 0.8, measured on this many objects:

| split | Non-Reflective objects | uncertainty |
|---|---|---|
| val | 58 | +/- 10.3 points |
| test | 58 | +/- 10.3 points |

## Images per source family (family = guess from file names)

| family | train | val | test |
|---|---|---|---|
| converted_name | 60 | 14 | 13 |
| d_digits | 190 | 44 | 43 |
| datacluster | 20 | 5 | 5 |
| digits_only | 167 | 37 | 37 |
| dscf_camera | 13 | 4 | 3 |
| gtsrb_like | 2 | 0 | 1 |
| img_camera | 102 | 23 | 23 |
| other | 60 | 14 | 15 |
| video_frame | 29 | 2 | 2 |
| whatsapp | 52 | 10 | 11 |

## Non-Reflective objects per source family

| family | train | val | test |
|---|---|---|---|
| converted_name | 13 | 2 | 2 |
| d_digits | 176 | 35 | 36 |
| datacluster | 4 | 1 | 1 |
| digits_only | 16 | 3 | 3 |
| dscf_camera | 9 | 1 | 1 |
| gtsrb_like | 1 | 0 | 0 |
| img_camera | 62 | 12 | 12 |
| other | 14 | 3 | 2 |
| video_frame | 22 | 0 | 0 |
| whatsapp | 4 | 1 | 1 |

## Problems

None.
