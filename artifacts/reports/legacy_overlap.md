# Legacy training-data overlap

- Generated (UTC): 2026-12-06T05:27:29+00:00
- Legacy images compared: 2260 (from E:\DataScience Course\Project_338\legacy_dataset)
- Look-alike rule: perceptual hash within 32 bits (same as our own split)

| split | our images | seen by legacy | clean | exact file | same name | look-alike |
|---|---|---|---|---|---|---|
| test | 153 | 133 | 20 | 0 | 113 | 133 |
| val | 153 | 131 | 22 | 0 | 104 | 128 |

'Seen' means at least one signal matched, so it is a lower bound on the true overlap (a legacy picture that was resized, cropped or re-photographed may not match). 'Clean' images can still have been seen if a signal was missed.
