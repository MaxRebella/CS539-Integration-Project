# P2 — SAM Leaf Localization

Yu Chen (P2)

**Stage 1 of the pipeline:** a frozen SAM 2.1 Hiera Tiny model segments the tomato leaf. The leaf crop (224 × 224) is then passed to the MobileNetV2 classifier (P3).

## Files
| File | What it is |
|---|---|
| `sam_crop.py` | The crop module: `load_predictor()` and `crop_leaf()`. P3/P4 import this. |
| `P2_SAM_Crop_Check.ipynb` | 50-image crop check (25 PlantVillage + 25 PlantDoc), comparing 3 crop variants |
| `crop_check.png` | Grid of original \| SAM mask \| crop for all 50 images |
| `P2_SAM_Accuracy.ipynb` | Accuracy test: P1's CNN on full images vs center crop vs SAM crop |
| `accuracy_results.csv`, `accuracy_confusion.png` | Output of the accuracy test |

## How to use (for P3 / P4)
```python
from sam_crop import load_predictor, crop_leaf
predictor = load_predictor()            # frozen SAM 2.1 Hiera Tiny, picks cuda / mps / cpu
crop = crop_leaf(pil_image, predictor)  # PIL image in -> 224 x 224 PIL image out
```
Requires `pip install git+https://github.com/facebookresearch/sam2.git`. In Colab, download the module with
`urllib.request.urlretrieve("https://raw.githubusercontent.com/MaxRebella/CS539-Integration-Project/main/P2/sam_crop.py", "sam_crop.py")`.

## How to run
- **Colab:** open a notebook and choose a GPU runtime. Both notebooks download `sam_crop.py` themselves.
- PlantVillage is downloaded from Hugging Face (`mohanty/PlantVillage`, about 2.2 GB). PlantDoc is cloned from `pratikkayal/PlantDoc-Dataset`.
- Run the crop check first, then set `SAM_MODE` / `SAM_MIN_AREA` in the accuracy notebook to the winning variant.

## Method
1. Load SAM 2.1 Hiera Tiny (`facebook/sam2.1-hiera-tiny`). It stays frozen, with no training.
2. Prompt SAM with one positive point at the image center. SAM returns 3 masks.
3. Pick a mask: the highest-scoring one (`mode="best_score"`) or the largest one (`mode="largest"`).
4. **Small-mask fallback:** if the mask covers < 5% of the image, SAM has usually picked a lesion rather than the leaf, so use a center crop instead.
5. Otherwise, crop a square box around the mask center with 10% padding, kept inside the image, and resize it to 224 × 224. The square box means the crop is never stretched.
6. Check each crop by eye: does it contain the whole leaf?

Proposal rule: ≥ 40/50 pass → keep SAM, otherwise fall back to a center crop.

## Results: crop check (50 images)
| Variant | PlantVillage | PlantDoc | Total |
|---|---|---|---|
| A. best-score mask (first run, Nov 21) | 24 / 25 | 18 / 25 | **42 / 50** |
| B. best-score mask + small-mask fallback | _ / 25 | _ / 25 | _ / 50 |
| C. largest mask + small-mask fallback | _ / 25 | _ / 25 | _ / 50 |

**Decision:** _(fill in after the re-run)_

Variant A failed images (index in `crop_check.png`): 22, 29, 30, 31, 34, 38, 43, 45.

The very first run used a rectangular crop box and scored 41/50. #26 was stretched into a blur and failed. The square box fixed that one.

## Results: does the crop help the classifier?
P1's CNN, trained on full PlantVillage images (same 70/15/15 split, seed 539, 15 epochs), tested three ways:

| Test set | n | Full image | Center crop | SAM crop |
|---|---|---|---|---|
| PlantVillage test (lab) | 675 | _ | _ | _ |
| PlantDoc tomato (real-world) | 262 | _ | _ | _ |
| PlantDoc test folder only | 27 | _ | _ | _ |

_(accuracy; macro-F1 and confusion matrices are in `accuracy_results.csv` / `accuracy_confusion.png`)_

PlantDoc's tomato test folder has only 27 images, too few to compare reliably. Nothing in this pipeline trains on PlantDoc, so all 262 tomato images (train + test folders) are unseen external data and are used for evaluation.

**Finding:** _(fill in: does SAM help on real-world photos? how big is the lab-vs-real gap?)_

## Problems found
- **SAM picks a lesion or part of the leaf instead of the whole leaf** (#22, #29, #30, #31, #34). The center point often lands on a diseased spot, and SAM segments only that spot. This happens most with blight. Targeted by the small-mask fallback and the largest-mask option.
- **Cluttered real-world photos** (#43 whole plant, #45 pile of leaves): there is no single leaf at the center, so the crop is meaningless.
- **Bad data in PlantDoc:** #38 is a text-and-photo collage, not a leaf photo. Some PlantDoc images also carry watermarks or copyright text.
- **Lab-vs-real gap:** segmentation is near-perfect on PlantVillage and much weaker on PlantDoc. This matches the proposal's concern.
- **Overlapping leaves** sometimes end up in the crop with the target leaf (#32, #35). These still pass because the target leaf is complete.

## Limitations
- The accuracy test uses P1's small CNN, not P3's MobileNetV2. P3 can rerun `P2_SAM_Accuracy.ipynb` with their model by replacing the model cell.
- The crop check is judged by eye on 50 images.

## Fixes
- [x] **Square crop box:** no more stretching. It raised the result from 41 to 42 out of 50.
- [x] **Small-mask fallback** (< 5% of the image → center crop), in `sam_crop.py`.
- [x] **Largest-mask option** (`mode="largest"`), in `sam_crop.py`.
- [ ] Possibly prompt with several points.
