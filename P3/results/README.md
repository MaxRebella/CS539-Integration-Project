# Recorded results

These files are preserved from the original real-data CPU execution. They have not been regenerated during the December 6 reorganization.

- `full/`: MobileNetV2 no-SAM baseline, 3,145 training and 675 development images.
- `pilot/`: matched 300-image training / 675-image development comparison using no-SAM versus the LEGACY highest-score SAM crop without a 5% fallback.
- `sam_cache_metadata/` and SAM logs: metadata for the legacy crop cache, not P2 variant C.

No P2-C-compatible training, final PlantVillage classification or PlantDoc classification results are included. New runs must use a new experiment and crop-cache directory. See the package README for actual metric values and pending work.
