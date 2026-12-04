# P2 — SAM Leaf Localization

Yu Chen (P2)

**Stage 1 of the pipeline:** a frozen SAM 2.1 Hiera Tiny model segments the tomato leaf. The leaf crop (224 × 224) is then passed to the MobileNetV2 classifier (P3).

## Files
| File | What it is |
|---|---|
| `sam_crop.py` | The crop module: `load_predictor()` and `crop_leaf()`. P3/P4 import this. |
| `P2_SAM_Crop_Check.ipynb` | 50-image crop check (25 PlantVillage + 25 PlantDoc), comparing 3 crop variants |
| `crop_check.png` | Grid for all 50 images: original \| SAM mask \| crop A \| crop B \| crop C |
| `P2_SAM_Accuracy.ipynb` | Accuracy test: P1's CNN on full images vs center crop vs SAM crop |
| `accuracy_results.csv`, `accuracy_confusion.png` | Output of the accuracy test |

## How to use (for P3 / P4)
```python
from sam_crop import load_predictor, crop_leaf
predictor = load_predictor()            # frozen SAM 2.1 Hiera Tiny, picks cuda / mps / cpu
crop = crop_leaf(pil_image, predictor)  # PIL image in -> 224 x 224 PIL image out (variant C)
```
Requires `pip install git+https://github.com/facebookresearch/sam2.git`. In Colab, download the module with
`urllib.request.urlretrieve("https://raw.githubusercontent.com/MaxRebella/CS539-Integration-Project/main/P2/sam_crop.py", "sam_crop.py")`.

## How to run
- **Colab:** open a notebook and choose a GPU runtime (T4). Both notebooks download `sam_crop.py` themselves.
- PlantVillage is downloaded from Hugging Face (`mohanty/PlantVillage`, about 2.2 GB). PlantDoc is cloned from `pratikkayal/PlantDoc-Dataset`.
- SAM speed on a T4: about 0.2 s per image (PlantVillage) and 0.3 s per image (PlantDoc).

## Method
1. Load SAM 2.1 Hiera Tiny (`facebook/sam2.1-hiera-tiny`). It stays frozen, with no training.
2. Prompt SAM with one positive point at the image center. SAM returns 3 masks.
3. Pick a mask: the highest-scoring one (`mode="best_score"`) or the largest one (`mode="largest"`, the default).
4. **Small-mask fallback:** if the mask covers < 5% of the image, SAM has found nothing useful, so use a center crop instead.
5. Otherwise, crop a square box around the mask center with 10% padding, kept inside the image, and resize it to 224 × 224. The square box means the crop is never stretched.
6. Check each crop by eye: does it contain the whole leaf?

Proposal rule: ≥ 40/50 pass → keep SAM, otherwise fall back to a center crop.

## Results: crop check (50 images, Dec 4 Colab run)
| Variant | PlantVillage | PlantDoc | Total |
|---|---|---|---|
| A. best-score mask | 24 / 25 | 16 / 25 | 40 / 50 |
| B. best-score mask + small-mask fallback | 24 / 25 | 18 / 25 | 42 / 50 |
| **C. largest mask + small-mask fallback** | **25 / 25** | **21 / 25** | **46 / 50** |

**Decision: keep SAM, variant C** (now the default in `sam_crop.py`).

Failed images (index in `crop_check.png`):
- A: 22, 25, 26, 29, 32, 37, 42, 43, 44, 45
- B: 22, 26, 29, 32, 42, 43, 44, 45
- C: 26, 42, 43, 44

What each fix did:
- **Small-mask fallback (A → B)** fixes #25 and #37, where the mask covered only 4.1% and 2.7% of the image. It does not help #22, #29, #32 or #45, where SAM picked a lesion or one leaflet but the mask still covers 6–17% of the image.
- **Largest mask (B → C)** fixes those four: the largest of SAM's 3 masks is the whole leaf, not the lesion. It did not break any crop that A got right.
- **Still failing under C:** #26 is a text-and-photo collage (bad data). #42, #43 and #44 are whole-plant or leaf-pile scenes with no single leaf, so the fallback center crop contains no target leaf.
- #45 under C shows the whole small plant with every leaf complete, and was counted as a pass. Counted as a fail, C is 45/50.

Notes:
- The PlantDoc half of the sample differs from the Nov 21 run (first run 42/50 with variant A). `Path.iterdir()` lists files in a different order on Colab than on macOS, so `random.sample` picked different PlantDoc images. The PlantVillage half is identical. All numbers above are from the Dec 4 run.
- The very first version used a rectangular crop box and stretched thin leaves into a blur. The square box fixed that.

## Results: does the crop help the classifier?
P1's CNN, trained on full PlantVillage images (same 70/15/15 split as P1: 3150 / 675 / 675, seed 539, 15 epochs; dev accuracy 93.6%), then tested three ways. This run used crop **variant B** (best-score mask + fallback). It was run before variant C won the crop check.

| Test set | n | Full image | Center crop | SAM crop (B) |
|---|---|---|---|---|
| PlantVillage test (lab) | 675 | 94.2% | 94.2% | 94.2% |
| PlantDoc tomato (real-world) | 262 | 41.2% | 42.4% | 42.7% |
| PlantDoc test folder only | 27 | 40.7% | 37.0% | 40.7% |

Macro-F1: PlantVillage 0.93 in all three modes; PlantDoc 0.23 / 0.25 / 0.25. Full table in `accuracy_results.csv`, confusion matrices in `accuracy_confusion.png`.

PlantDoc's tomato test folder has only 27 images, too few to compare reliably. Nothing in this pipeline trains on PlantDoc, so all 262 tomato images (train + test folders) are unseen external data and are used for evaluation.

**Findings:**
1. **On lab photos, cropping changes nothing.** In PlantVillage the leaf already fills the frame, so the SAM crop is nearly the whole image.
2. **On real-world photos, the classifier collapses, whatever the crop.** The confusion matrices show the CNN labels almost every PlantDoc image "late blight": 54–58 of 63 healthy leaves and 81 of 88 early-blight leaves. Late blight is 111 of the 262 images, so always answering "late blight" scores 42.4%, which is what all three modes get. The ±1-point differences are noise (about ±3% on 262 images).
3. **So the lab-vs-real gap is in the classifier, not the localization.** SAM finds the leaf in 21/25 PlantDoc images (variant C), but a small CNN trained only on PlantVillage cannot classify a well-cropped field photo. Cropping alone does not close the domain gap. This supports using a pretrained backbone (P3's MobileNetV2) and/or real-world training data. The numbers above are the baseline for P3 to beat.

## Problems found
- **SAM picks a lesion or part of the leaf instead of the whole leaf** when the center point lands on a diseased spot (most often with blight). Fixed by choosing the largest mask (variant C).
- **Cluttered real-world photos** (whole plant, pile of leaves): there is no single leaf at the center, so the crop is meaningless. Not fixed; a center-point prompt cannot handle these.
- **Bad data in PlantDoc:** text-and-photo collages, plus watermarks and copyright text on some images.
- **Lab-vs-real gap:** segmentation is near-perfect on PlantVillage and weaker on PlantDoc, and classification on PlantDoc is no better than always predicting the majority class (see above).

## Limitations
- The accuracy test uses P1's small CNN, not P3's MobileNetV2, and crop variant B rather than C. P3 can rerun `P2_SAM_Accuracy.ipynb` with their model by replacing the model cell and setting `SAM_MODE = "largest"`.
- The crop check is judged by eye on 50 images.
- The CNN was trained on full images only. The notebook has an optional cell (`RUN_SAM_TRAINING`) that trains on SAM crops as well; it was not run.

## Fixes
- [x] **Square crop box:** no more stretching.
- [x] **Small-mask fallback** (< 5% of the image → center crop): 40 → 42/50.
- [x] **Largest-mask option** (`mode="largest"`): 42 → 46/50.
- [ ] Possibly prompt with several points, to handle cluttered scenes.
