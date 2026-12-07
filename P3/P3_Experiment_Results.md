# P3 Experiment Results

## Recorded executions

The completed experiments used real PlantVillage images and ImageNet-pretrained MobileNetV2. `P3_Real_Baseline.ipynb`, `P3_Real_Matched_Pilot.ipynb` and their saved results are preserved unchanged. The configurable notebook is not evidence of a new completed run.

All rows below use the same **675-image development set**. They are preliminary image-level results, not final-test or PlantDoc classification results.

| Recorded experiment | Train images | Maximum epochs | Completed epochs | Best epoch | Dev accuracy | Dev macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| Full no-SAM baseline | 3,145 | 15 | 13, early stopping | 8 | 99.11% | 0.9907 |
| Matched pilot: no-SAM | 300 | 3 | 3 | 3 | 89.04% | 0.8823 |
| Matched pilot: LEGACY SAM | 300 | 3 | 3 | 2 | 80.59% | 0.7313 |

Only the two pilot arms form a controlled comparison. They share training/development IDs, seed 539, pretrained initialization recipe, augmentation, loss, optimizer, checkpoint-selection policy and maximum budget. Each used 100 training images per class, two head-training epochs and one fine-tuning epoch. The full baseline is a separate reference, not a matched comparison with the SAM pilot.

The legacy SAM pilot selected the highest-score mask and had no 5% small-mask fallback. **It is not P2 C or C-v2.** Its development performance was lower than no-SAM; early-blight recall was 28.67% versus 91.33%. This single-seed, short-budget pilot does not establish the effect of the new crop method or explain the error cause.

## Data limitations

The shared 4,500-image recipe originally split 3,150/675/675 train/dev/test. Five training images exactly duplicated development/test files and were excluded, leaving 3,145 full-training candidates. Physical-leaf grouping and near-duplicate relationships remain unverified. The original manifest and recorded exclusions are retained.

PlantDoc's 262 images are external and untrained-on but were used in pipeline development, so they are not an untouched holdout. P2's latest 46/50 (92%) is manual crop acceptance. Its 94.2% PlantVillage and 41.2% full-image / 42.4% center-crop / 42.7% SAM PlantDoc scores belong to P1 small-CNN inference B, not P3 training results.

## Pending C-v2 work

The new default uses P2 C geometry: largest mask, center fallback below 5% mask area, 10% square padding and 224-pixel output. The exact read-only Yu source in `p2_sam_crop.py` is wrapped by `p3_sam.py` with auditable caching. New cache/run names separate it from legacy artifacts.

All C-v2 training and evaluation, the full-data matched comparison and final evaluations remain pending. Review crops and development errors before a matched rerun. Strict final safeguards remain enabled by default; a separately frozen image-level evaluation may be reported with explicit grouping limitations. Diagnostic external evaluation must not be described as untouched final evaluation.

This reorganization performed no new disease-classification experiment or repository push.
