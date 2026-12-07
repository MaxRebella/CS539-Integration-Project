# P3 Usage

## Local Jupyter

1. Create a Python environment, install `requirements.txt`, and open `P3_MobileNetV2_Training_Evaluation.ipynb`. Local Jupyter is the default; hosted execution is optional. No repository connection is required.
2. Set local data, work, results and crop-cache paths. Disable optional mounted cloud storage for local use. The data root contains `healthy/`, `early_blight/` and `late_blight/`; labels are 0, 1 and 2 respectively. Images and weights are not embedded in the notebook.
3. Inspect the configuration before running. Begin with pilot mode and a matched no-SAM/C-v2 comparison. Install the optional upstream SAM2 dependency before enabling SAM crops. Run cells in order only when ready to start a new experiment.
4. Use fresh C-v2 experiment and cache names. Changing inputs, splits, crop settings or training configuration requires separate outputs; preserve existing runs and do not bypass cache/resume checks.

## Crop method and provenance

The current default C-v2 adapter follows P2 C: choose the largest mask, use a center-crop fallback when mask area is below 5%, apply 10% square padding and resize to 224 pixels. Bounding-box crops retain original background pixels; they are not binary-mask background removal.

`p2_sam_crop.py` is exact, read-only vendored Yu source. `p3_sam.py` wraps parity geometry and records auditable cache provenance. Never reuse the old highest-score/no-5%-fallback cache as C-v2. Do not use crop-review montages as training images.

The two `P3_Real_*.ipynb` notebooks and recorded results remain unchanged. `legacy_run_scripts/` preserves old execution scripts; do not execute them unchanged against the new C-v2 pipeline. All C-v2 training and evaluation are pending.

## Split and evaluation

The shared local recipe uses 4,500 images, seed 539 and original train/dev/test counts of 3,150/675/675. Exclude five exact-duplicate training images, leaving 3,145 candidates. Retain the original manifest and exclusion audit. Physical-leaf grouping and near duplicates are unverified; do not invent leaf IDs.

Keep final-test execution off during development and retain the configurable strict final guard by default. Freeze the model, preprocessing, threshold and split before evaluation. A deliberately selected frozen image-level evaluation can be reported with its grouping limitation; it is not verified leaf-grouped evaluation. Audit overlap with P2 development images and never tune on test results.

PlantDoc's 262 images are external and untrained-on but were used in pipeline development. Label evaluation on them diagnostic external evaluation, not untouched final-holdout evaluation. Any untouched external subset needs documented provenance and exclusions.

## Handoff

Deliver the extracted `P3` folder and `P3_GitHub_Updated_English.zip`. Keep datasets, caches and checkpoints out of the code repository. This reorganization performed no new disease-classification experiment or repository push.
