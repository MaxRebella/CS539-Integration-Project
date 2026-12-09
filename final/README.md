# Final Integrated System (P4)

This folder holds the integrated, end-to-end version of the Confidence-Aware Tomato Leaf Health Assistant. It combines the team's components into one notebook that takes a tomato leaf photo and returns either a diagnosis with a confidence score or a request to retake the photo.

## What is in this folder

- CS 539 Integration project.ipynb is the integrated pipeline. It runs top to bottom in Google Colab and has saved outputs, including the system trace and the bad photo demos.
- README.md is this file.

## What the system does

A photo passes through three connected stages.

1. SAM 2.1 Hiera Tiny (frozen, not trained). It is prompted with one point at the image center and returns the largest candidate mask. The mask size and fallback status are used to check that a leaf was actually isolated.
2. MobileNetV2 (trained by our team). It classifies the full image as healthy, early blight, or late blight and outputs softmax probabilities.
3. Confidence module (rule-based). It requests a retake if the SAM mask covers under 10% or over 90% of the image, if SAM used its fallback crop, or if the top confidence is below 0.923. Otherwise it returns the diagnosis and its confidence.

The classifier sees the full image and SAM acts as a check on the photo. This differs from our proposal, which passed SAM's crop to the classifier. We changed it because the classifier was trained on full images and our matched pilot showed that crops from the earlier SAM method lowered early blight accuracy.

## How to run it

1. Open CS 539 Integration project.ipynb in Google Colab.
2. Set the runtime to a T4 GPU (Runtime, then Change runtime type).
3. Choose Run all. If Colab asks for permissions, allow them.

The notebook then does the following automatically.

- Clones this repository and installs the requirements from P3, plus the SAM 2 package from Meta's GitHub.
- Downloads the PlantVillage dataset from Hugging Face (about 2.2 GB, first run only) and keeps only the three tomato classes.
- Rebuilds the exact train and development splits from the saved manifests in P3/manifests, including the exclusion of five duplicate training images. This gives 3,145 training images and 675 development images.
- Retrains MobileNetV2 with the recorded P3 recipe, or resumes if a run folder already exists.
- Downloads the SAM 2.1 Hiera Tiny weights from Hugging Face.
- Selects the confidence threshold on the development predictions and runs the demo.

Expect roughly 15 to 30 minutes in total on a T4, most of it dataset download and training. Trained checkpoints are not stored in the repository, so the notebook retrains the classifier. The model is saved to the run folder set in the training cell. Colab's local storage resets when a session ends, so download the run folder if you want to keep it.

## Results (development set, 675 images)

- Accuracy is 99.11% and macro-F1 is 0.9902.
- Per-class recall is 99.58% for healthy, 99.33% for early blight, and 98.61% for late blight.
- The confidence threshold of 0.923 was selected on the development set. It accepts 97.6% of images at 99.5% accuracy.
- Six development images were misclassified. Four were on the early and late blight boundary, one healthy leaf was called early blight, and one late blight leaf was called healthy with 1.000 confidence, which no threshold could catch.
- A blurry photo triggered a retake because its confidence was low (0.52).
- A synthetic noise image was called healthy at about 100% confidence by the classifier alone. The SAM mask covered 100% of the image, and the mask size rule turned this into a retake request.

These are development results. We did not run a final evaluation on the held-out test set, so the results may be optimistic.

## Limitations

- PlantVillage photos are clean lab images, so real garden photos will likely score lower. We did not measure the final system on PlantDoc.
- The splits are by image and not by physical leaf, so near-duplicate photos may sit on both sides of a split and inflate scores.
- Softmax confidence is an uncalibrated score and not a true probability. The classifier is overconfident on inputs that contain no leaf.
- The 10% and 90% mask limits were set by hand and tested on only a few examples.
- The final crop method has not been evaluated in a matched training run.

## Where the rest of the team's work lives

- P1 has the data pipeline, split recipe, and baseline small CNN (Max Rebella).
- P2 has the SAM crop method, crop checks, and the SAM against no-SAM comparison (Yu Chen).
- P3 has the MobileNetV2 training and evaluation code, manifests, and recorded results (Yifeng Peng).
- final has the integrated system, confidence module, and this README (Navya Agrawal).

This notebook reuses the P3 training and data code and the P3 manifests directly. It does not modify any teammate's files.

## Sources

PlantVillage (Hughes and Salathe, 2015), PlantDoc (Singh et al., 2020), MobileNetV2 (Sandler et al., 2018), and SAM 2 (Ravi et al., 2024). Full references are in the project report.
