"""P2 — SAM 2.1 leaf crop (Stage 1 of the pipeline).

Usage (P3 / P4):
    from sam_crop import load_predictor, crop_leaf
    predictor = load_predictor()
    crop = crop_leaf(pil_image, predictor)      # 224 x 224 PIL image

Needs: pip install git+https://github.com/facebookresearch/sam2.git
"""
import numpy as np
from PIL import Image

SIZE = 224


def load_predictor(device=None):
    """Load the frozen SAM 2.1 Hiera Tiny predictor (no training)."""
    import torch
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    if device is None:
        device = ("cuda" if torch.cuda.is_available()
                  else "mps" if torch.backends.mps.is_available() else "cpu")
    return SAM2ImagePredictor.from_pretrained("facebook/sam2.1-hiera-tiny", device=device)


def center_crop(image, size=SIZE):
    """Largest centered square, resized to size x size (no stretching)."""
    w, h = image.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    return image.crop((left, top, left + side, top + side)).resize((size, size))


def get_mask(image, predictor, mode="best_score"):
    """One positive point at the image center -> one of SAM's 3 masks.

    mode="best_score": the mask SAM scores highest (original method).
    mode="largest":    the largest of the 3 masks (whole leaf rather than a lesion).
    """
    w, h = image.size
    predictor.set_image(np.array(image))
    masks, scores, _ = predictor.predict(point_coords=np.array([[w / 2, h / 2]]),
                                         point_labels=np.array([1]),
                                         multimask_output=True)
    if mode == "largest":
        i = int(np.argmax([m.sum() for m in masks]))
    elif mode == "best_score":
        i = int(np.argmax(scores))
    else:
        raise ValueError(f"unknown mode: {mode}")
    return masks[i].astype(bool)


def crop_from_mask(image, mask, pad=0.10, min_area=0.05, size=SIZE):
    """Padded SQUARE box around the mask, kept inside the image, resized to size x size.

    Small-mask fallback: if the mask covers less than `min_area` of the image
    (usually SAM picked a lesion, not the leaf) -> center crop instead.
    Set min_area=0 to turn the fallback off.
    Returns (crop, used_fallback).
    """
    w, h = image.size
    ys, xs = np.where(mask)
    if len(xs) == 0 or mask.sum() / (w * h) < min_area:
        return center_crop(image, size), True

    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    side = min(max(xs.max() - xs.min(), ys.max() - ys.min()) * (1 + 2 * pad), w, h)
    left = min(max(cx - side / 2, 0), w - side)
    top = min(max(cy - side / 2, 0), h - side)
    box = (int(left), int(top), int(left + side), int(top + side))
    return image.crop(box).resize((size, size)), False


def crop_leaf(image, predictor, mode="best_score", pad=0.10, min_area=0.05, size=SIZE):
    """PIL image -> 224 x 224 leaf crop. The one function P3/P4 need."""
    mask = get_mask(image, predictor, mode)
    crop, _ = crop_from_mask(image, mask, pad, min_area, size)
    return crop
