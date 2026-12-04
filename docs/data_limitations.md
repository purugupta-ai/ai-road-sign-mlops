# Known data limitations

Status: Phase 3, 2026-12-04. Produced with code commit dd2bd64.
Numbers come from the files in artifacts/reports/ and can be rebuilt with
`python -m src.validation.run_all`.

## 1. Provenance and licences
- All images come from public datasets (Roboflow Universe and Kaggle), collected by the
  project owner. The source of each image was not recorded. Dataset names and licences are
  NOT yet documented.
- Some images show stock-photo watermarks. They may carry usage restrictions. Keep the
  dataset private until licences are checked. This is not legal advice.
- "Source family" in the reports is a guess from file names, not verified provenance.

## 2. What the labels mean
- Owner's rule: a sign is Non-Reflective when it is visibly rusted, faded, peeled, dirty,
  vandalised, broken, destroyed, scribbled on, or has too many marks on it. Otherwise it is
  Reflective.
- The label describes VISIBLE CONDITION. It is not a measurement of retroreflectivity (RA),
  which needs a calibrated retroreflectometer. The model estimates appearance only.
- All labels were made by one person. Labelling consistency has not been measured.

## 3. Annotation format
- 1277 polygons and 35 rectangles (the rectangles are believed to be hand drawn: their
  confidence field is blank). Raw polygons are preserved untouched in data/raw.
- The detector is trained on the enclosing rectangle of each polygon. For polygons, these
  boxes match Roboflow's own values to within 0.0009 px. Boxes are looser than the sign
  outline (typical polygon fill is about 78 percent of the box), so crops contain background.

## 4. Label quality
- Owner corrections applied (configs/label_corrections.csv): 3 relabelled objects and 1
  rectangle on empty sky dropped. 2 incomplete copies excluded (configs/image_exclusions.csv).
- 6 redundant outlines (same class, IoU >= 0.9, same sign) are ignored in the curated table.
- Missing labels exist. Among 51 compared look-alike pairs, 6 disagree about which signs are
  labelled (9 findings). 11 images are on the review list
  (data/validated/label_review_candidates.csv). The true missing-label rate is unknown: no
  check can find an unlabelled sign that has no labelled twin.

## 5. Near-duplicates and leakage
- 54 look-alike pairs (84 images) were found within 16 bits of a 256-bit hash. 26 of those
  pairs sit in different splits of Roboflow's own train/valid/test split, so a random split
  would leak. Many look-alikes share an original file name, which points to upstream copies.
- The hash finds copies of one scene (frames, flips, brightness, compression). It does not
  reliably find the same sign photographed from another position, or heavily cropped or
  rotated copies. Test scores may therefore be somewhat optimistic.

## 6. Shortcut risks
- Relative sign size and source family each predict the class far better than chance
  (see artifacts/reports/bias_report.md). Every model must be reported next to these
  baselines and must clearly beat them.
- The `d####` family is about 78 percent Non-Reflective (247 of 317 objects) and supplies
  about 57 percent of all Non-Reflective objects (247 of 437).
- Black bars: 174 of 1003 images. Inside the `d####` family, padded and unpadded images have
  similar Non-Reflective shares (74 and 85 percent), so bars mark the family and do not
  predict the class by themselves.
- Stock-photo watermarks are visible on some images and could act as a shortcut.

## 7. Image properties
- Size range 68x63 to 5312x4160 pixels. 773 of 1003 images are exactly 640x640 (resized
  upstream). 21 images have an alpha channel. 6 need EXIF rotation, 1 has an invalid
  orientation tag. 12 images exceed 12 megapixels.

## 8. Statistical limits
- Outside the `d####` family there are 190 Non-Reflective objects, fewer in scene-type
  photos. A test slice of a few dozen objects gives recall and precision estimates with an
  uncertainty of roughly 15 points or more. Targets (precision 85 percent, recall 80 percent)
  are indicative and cannot be proven on this test set alone.

## 9. Not covered
- No photos taken by the project owner and no external test set yet.
- Geographic, lighting and weather coverage is unknown.
- No field measurements of reflectivity.

## 10. Reproducibility
- Raw data fingerprint: ac45ead34c2f2067238febfed7ca1d9825d525d11cf3a5c068b394fb58905db1
- Rebuild all checks with `python -m src.validation.run_all`