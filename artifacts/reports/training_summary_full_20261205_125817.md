# Training run full_20261205_125817

- Generated (UTC): 2026-12-05T15:40:38+00:00
- Seeds: [42, 43, 44]  |  split: validation (the test split is not touched until Phase 8)

## Non-Reflective, mean ± std over seeds

| architecture | seeds | recall | precision | AP50 | signs found | class right when found |
|---|---|---|---|---|---|---|
| 1: YOLO26s alone | 3 | 0.7356 ± 0.0554 | 0.7188 ± 0.0163 | 0.7033 ± 0.0375 | 0.9037 ± 0.0092 | 0.8797 ± 0.0063 |
| 2: YOLO26s + ConvNeXt-Tiny | 3 | 0.6954 ± 0.0398 | 0.6811 ± 0.0613 | 0.6608 ± 0.023 | 0.8788 ± 0.0134 | 0.8621 ± 0.0051 |

## Shortcut baselines on validation (for reference)

| baseline | balanced accuracy | recall | precision |
|---|---|---|---|
| majority class | 0.5 | 0.0 | None |
| source family | 0.7552 | 0.6034 | 0.7447 |
| box area | 0.8268 | 0.7931 | 0.7188 |
| source family + box area | 0.8268 | 0.7931 | 0.7188 |

Baselines classify objects that are already boxed; the detectors also have to find the signs, so the two are not directly comparable. The like-for-like comparison on a common set is Phase 8.
