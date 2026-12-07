# Shortcut baselines

- Generated (UTC): 2026-12-07T04:14:10+00:00
- Code commit: `22e32a005c88cb562567c6fcda594aa29df1db28` (code changed since commit: True)
- Positive class: Non-Reflective. Fitted on train objects, scored on val and test objects with the true boxes given.

A trained model must clearly beat these numbers on val and test, otherwise it may only have learned the shortcut.

## val (58 Non-Reflective objects)

| baseline | accuracy | balanced accuracy | Non-Reflective recall | Non-Reflective precision |
|---|---|---|---|---|
| majority class | 0.6898 | 0.5 | 0.0 (0.0 to 0.0621) | None |
| source family | 0.8128 | 0.7552 | 0.6034 (0.4749 to 0.7191) | 0.7447 |
| box area | 0.8396 | 0.8268 | 0.7931 (0.6723 to 0.8775) | 0.7188 |
| source family + box area | 0.8396 | 0.8268 | 0.7931 (0.6723 to 0.8775) | 0.7188 |

## test (58 Non-Reflective objects)

| baseline | accuracy | balanced accuracy | Non-Reflective recall | Non-Reflective precision |
|---|---|---|---|---|
| majority class | 0.6915 | 0.5 | 0.0 (0.0 to 0.0621) | None |
| source family | 0.8138 | 0.7604 | 0.6207 (0.492 to 0.7344) | 0.7347 |
| box area | 0.8457 | 0.8359 | 0.8103 (0.6915 to 0.8907) | 0.7231 |
| source family + box area | 0.8298 | 0.8244 | 0.8103 (0.6915 to 0.8907) | 0.6912 |
