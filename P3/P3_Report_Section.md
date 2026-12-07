## P3: Completed Results and Next Steps

P3 implemented training and evaluation for ImageNet-pretrained MobileNetV2. The completed full no-SAM baseline used 3,145 training images, stopped after 13 epochs and selected epoch 8, achieving 99.11% accuracy and 0.9907 macro-F1 on 675 development images.

The controlled pilot used identical 300-image training selections and 675-image development sets, with two head-training epochs plus one fine-tuning epoch per arm. No-SAM achieved 89.04% accuracy/0.8823 macro-F1 (best epoch 3); LEGACY SAM achieved 80.59%/0.7313 (best epoch 2). The legacy highest-score-mask method lacked the 5% fallback and is not P2 C. Its negative pilot result does not establish C-v2 performance.

The reorganized workflow defaults to local Jupyter and P2-C-compatible largest-mask cropping, a 5% small-mask center fallback, 10% square padding and 224-pixel output, with separate auditable caches. All C-v2 training/evaluation and the full-data matched comparison remain pending.

Five exact-duplicate training images were excluded; leaf grouping remains unverified. Scores are preliminary image-level development results. PlantDoc is external and untrained-on but was used for pipeline development, not untouched final evaluation. Recorded notebooks/results remain unchanged. This reorganization performed no new disease-classification experiment or repository push.
