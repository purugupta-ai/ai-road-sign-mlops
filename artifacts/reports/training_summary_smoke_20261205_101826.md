# Training run smoke_20261205_101826

- Generated (UTC): 2026-12-05T11:41:31+00:00
- Seeds: [42]  |  split: validation (the test split is not touched until Phase 8)

## Non-Reflective, mean ± std over seeds

| architecture | seeds | recall | precision | AP50 | signs found | class right when found |
|---|---|---|---|---|---|---|
| 1: YOLO26s alone | 1 | 0.4483 ± 0.0 | 0.1733 ± 0.0 | 0.1463 ± 0.0 | 0.2513 ± 0.0 | 0.5532 ± 0.0 |
| 2: YOLO26s + ConvNeXt-Tiny | 1 | 0.1379 ± 0.0 | 0.2857 ± 0.0 | 0.1897 ± 0.0 | 0.0749 ± 0.0 | 0.7857 ± 0.0 |

## Shortcut baselines on validation (for reference)

| baseline | balanced accuracy | recall | precision |
|---|---|---|---|
| majority class | 0.5 | 0.0 | None |
| source family | 0.7552 | 0.6034 | 0.7447 |
| box area | 0.8268 | 0.7931 | 0.7188 |
| source family + box area | 0.8268 | 0.7931 | 0.7188 |

Baselines classify objects that are already boxed; the detectors also have to find the signs, so the two are not directly comparable. The like-for-like comparison on a common set is Phase 8.
