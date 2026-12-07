# P3: Training and Evaluation

P3 uses ImageNet-pretrained MobileNetV2 for healthy, early-blight and late-blight classification. The configurable entry point is `P3_MobileNetV2_Training_Evaluation.ipynb`, with local Jupyter as the default workflow. Raw images, crop images and checkpoints are supplied separately.

## Completed results

These are recorded results on the same 675-image development set, not final-test results.

| Recorded experiment | Train images | Completed epochs | Best epoch | Dev accuracy | Dev macro-F1 |
|---|---:|---:|---:|---:|---:|
| Full no-SAM baseline | 3,145 | 13 | 8 | 99.11% | 0.9907 |
| Matched pilot: no-SAM | 300 | 3 | 3 | 89.04% | 0.8823 |
| Matched pilot: LEGACY SAM | 300 | 3 | 2 | 80.59% | 0.7313 |

Only the pilot pair is controlled: each arm used two head-training epochs plus one fine-tuning epoch. The legacy SAM method selected the highest-score mask without the 5% small-mask fallback. It is **not C or C-v2**. Its lower pilot performance does not establish C-v2 performance.

The shared 4,500-image recipe originally splits 3,150/675/675; excluding five exact-duplicate training images leaves 3,145 training candidates. Physical-leaf grouping and near duplicates remain unverified.

## Current C-v2 workflow

The new default follows P2 C: largest mask, center-crop fallback below 5% mask area, 10% square padding and 224-pixel output. `p2_sam_crop.py` is read-only, exact vendored Yu source; `p3_sam.py` wraps its geometry with an auditable cache. All C-v2 training and evaluation remain pending. Use new C-v2 cache and run names, never legacy outputs.

`P3_Real_Baseline.ipynb`, `P3_Real_Matched_Pilot.ipynb` and recorded results remain unchanged. `legacy_run_scripts/` is historical evidence, not instructions for running new C-v2 experiments.

See `USAGE.md`, `P3_Experiment_Results.md` and the ready-to-share `P3_Report_Section.md`. Strict final-evaluation safeguards remain enabled by default. PlantDoc is external and untrained-on, but its 262 images were used for pipeline development, not an untouched holdout.

Extract `P3_GitHub_Updated_English.zip` and submit the `P3` folder to GitHub, not the ZIP. Preserve P1/P2 work. This reorganization performed no new disease-classification experiment or repository push.
