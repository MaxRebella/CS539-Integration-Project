"""Auditable frozen SAM 2.1 crop cache, aligned with P2 variant C.

Default: center positive point, largest candidate mask, 5% small-mask
center-crop fallback, 10%-padded square box, and 224 x 224 RGB output.
The crop retains the original background inside the box. P2's geometry
and Pillow resize are preserved; a degenerate-box safeguard is added.

Each row supplies image_id, absolute image_path, label_id and split.
Only train/dev are accepted unless allow_evaluation=True is explicit.
Lossless PNGs use crop_root/(image_id + '.png'). Settings, source and
output hashes must match before a cache hit. Version-1 caches are rejected;
use a new directory rather than overwriting recorded legacy crops.

Dependencies and model loading are lazy. Importing does not install
packages or download weights. Inference is frozen and strictly
 deterministic with seed 539. A cache allows one writer, and its
manifest is checkpointed every 25 generated images.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path, PurePosixPath
import random
import tempfile
import time
from datetime import datetime, timezone
from collections.abc import Mapping
from contextlib import contextmanager
from numbers import Integral
import warnings

__all__ = ["cache_sam_crops"]

_SEED = 539
_SIZE = 224
_CHECKPOINT_EVERY = 25
_SETTINGS_NAME = "settings.json"
_MANIFEST_NAME = "crop_manifest.csv"
_LOCK_NAME = ".crop_cache.lock"
_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".gif"}
_FIELDS = [
    "image_id", "image_path", "label_id", "split", "leaf_id",
    "source_sha256", "settings_sha256", "crop_sha256", "bbox",
    "mask_fraction", "sam_score", "fallback_reason", "runtime_seconds",
    "source_width", "source_height", "crop_width", "crop_height",
    "device", "seed", "created_at_utc",
]


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _settings_hash(settings):
    return hashlib.sha256(_canonical_json(settings).encode("utf-8")).hexdigest()


def _version(*names):
    for name in names:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return "unavailable"


def _valid_id(value):
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise ValueError(f"image_id Must be a canonical relative POSIX Path:{value!r}")
    path = PurePosixPath(value)
    if (path.is_absolute() or path.as_posix() != value
            or any(part in {".", "..", ""} for part in value.split("/"))
            or any(ord(char) < 32 for char in value)):
        raise ValueError(f"image_id Invalid or contains path traversal:{value!r}")
    if path.parts[0] in {_SETTINGS_NAME, _MANIFEST_NAME, _LOCK_NAME}:
        raise ValueError(f"image_id conflicts with the cache control file:{value!r}")
    if path.suffix.lower() not in _SUFFIXES:
        raise ValueError(f"not supported image_id File extension:{value!r}")
    return value


def _safe_destination(root, image_id):
    cache_id = image_id + '.png'
    path = root.joinpath(*PurePosixPath(cache_id).parts)
    # Not allowed by any means symlink Redirect writes to another location,Even if it is still temporarily in root Within.
    current = root
    for part in PurePosixPath(cache_id).parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"crop Path contains symlink,Refuse to write:{current}")
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"crop Path traversal:{image_id!r}")
    return path


def _leaf_value(value):
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, bool) or not isinstance(value, (str, Integral)):
        raise ValueError("leaf_id Must be a string,Integer or None;DataFrame Please use a null value/Integer type")
    return str(value)


def _normalise_rows(rows, root, allow_evaluation):
    if hasattr(rows, "to_dict") and not isinstance(rows, Mapping):
        rows = rows.to_dict(orient="records")
    if isinstance(rows, (str, bytes, Mapping)):
        raise TypeError("rows Must be per-image dict an iterable of or DataFrame")
    result, seen = [], set()
    allowed = {"train", "dev"}
    if allow_evaluation:
        allowed.update({"test", "external_test"})
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"rows[{index}] is not dict/mapping")
        missing = {"image_id", "image_path", "label_id", "split"} - row.keys()
        if missing:
            raise ValueError(f"rows[{index}] Missing fields:{sorted(missing)}")
        image_id = _valid_id(row["image_id"])
        if image_id in seen:
            raise ValueError(f"image_id Duplicate(Includes cross- split Duplicate):{image_id}")
        seen.add(image_id)
        split = row["split"]
        if not isinstance(split, str) or split not in allowed:
            raise ValueError(
                f"{image_id}: split={split!r} rejected;By default, only train/dev,"
                "test/external_test Must be explicit allow_evaluation=True")
        label = row["label_id"]
        if isinstance(label, bool) or not isinstance(label, Integral):
            raise ValueError(f"{image_id}: label_id Must be an integer")
        source = Path(row["image_path"])
        if not source.is_absolute():
            raise ValueError(f"{image_id}: image_path Must be an absolute path")
        source = source.resolve(strict=True)
        if not source.is_file():
            raise ValueError(f"The source image is not a regular file:{source}")
        destination = _safe_destination(root, image_id)
        if source == destination or source.is_relative_to(root):
            raise ValueError(f"Source images must not come from crop_root or overwritten by output:{source}")
        result.append({"image_id": image_id, "image_path": str(source),
                       "label_id": str(int(label)), "split": split,
                       "leaf_id": _leaf_value(row.get("leaf_id"))})
    return sorted(result, key=lambda row: row["image_id"])


def _check_leaf_splits(rows):
    assignments = {}
    for row in rows:
        leaf_id = row["leaf_id"]
        if leaf_id:
            previous = assignments.setdefault(leaf_id, row["split"])
            if previous != row["split"]:
                raise ValueError(f"leaf_id={leaf_id!r} Across split:{previous}/{row['split']}")


def _fsync_directory(directory):
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_text(path, writer):
    fd, temporary = tempfile.mkstemp(prefix=".p3-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _save_manifest(path, records):
    def write(handle):
        writer = csv.DictWriter(handle, fieldnames=_FIELDS)
        writer.writeheader()
        writer.writerows(records[key] for key in sorted(records))
    _atomic_text(path, write)


def _save_crop(image, path, Image):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Lossless PNG,cannot convert .tmp treat as an image format suffix.
    fd, temporary = tempfile.mkstemp(prefix=".p3-crop-", suffix=path.suffix,
                                      dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            image.save(handle, format='PNG')
            handle.flush()
            os.fsync(handle.fileno())
        crop_hash = _sha256(temporary)
        os.replace(temporary, path)
        _fsync_directory(path.parent)
        return crop_hash
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def _cache_lock(root):
    try:
        import fcntl
    except ImportError as exc:
        raise RuntimeError("Cache requires an atomic lock Linux/Colab of fcntl Support") from exc
    lock_path = root / _LOCK_NAME
    if lock_path.is_symlink():
        raise ValueError("The cache lock file must not be symlink")
    with open(lock_path, "a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("This crop_root Being written by another process,Please try again later") from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _read_manifest(path, settings_sha256, root, allow_evaluation):
    if not path.exists():
        return {}
    records = {}
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != _FIELDS:
            raise ValueError("manifest schema Inconsistent/Corrupted;Please use a new crop_root")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("manifest Incomplete records exist")
            image_id = _valid_id(row["image_id"])
            if image_id in records:
                raise ValueError(f"manifest in image_id Duplicate:{image_id}")
            _safe_destination(root, image_id)
            if row["settings_sha256"] != settings_sha256:
                raise ValueError("manifest Settings hash mismatch;prohibit mixing,Please use a new crop_root")
            for field in ("source_sha256", "settings_sha256", "crop_sha256"):
                value = row[field]
                if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                    raise ValueError(f"manifest {image_id}: {field} Invalid")
            allowed = {"train", "dev"}
            if allow_evaluation:
                allowed.update({"test", "external_test"})
            if row["split"] not in allowed:
                raise ValueError("already exists cache Contains unauthorized split;Evaluation must be explicit allow_evaluation=True")
            try:
                int(row["label_id"])
                w, h = int(row["source_width"]), int(row["source_height"])
                box = json.loads(row["bbox"])
                valid_box = (isinstance(box, list) and len(box) == 4
                             and all(type(v) is int for v in box)
                             and 0 <= box[0] < box[2] <= w
                             and 0 <= box[1] < box[3] <= h)
                fraction, score = float(row["mask_fraction"]), float(row["sam_score"])
                runtime = float(row["runtime_seconds"])
                valid = (valid_box and 0 <= fraction <= 1 and math.isfinite(score)
                         and math.isfinite(runtime) and runtime >= 0
                         and int(row["crop_width"]) == _SIZE
                         and int(row["crop_height"]) == _SIZE
                         and int(row["seed"]) == _SEED
                         and row["fallback_reason"] in {"", "empty_mask", "small_mask", "degenerate_bbox"})
            except (ValueError, TypeError, IndexError):
                valid = False
            if not valid or not Path(row["image_path"]).is_absolute():
                raise ValueError(f"manifest Record corrupted:{image_id}")
            records[image_id] = row
    _check_leaf_splits(records.values())
    return records


def _resolve_device(torch, requested):
    if requested == "auto":
        requested = ("cuda" if torch.cuda.is_available() else
                     "mps" if hasattr(torch.backends, "mps")
                     and torch.backends.mps.is_available() else "cpu")
    resolved = torch.device(requested)
    if resolved.type not in {"cuda", "mps", "cpu"}:
        raise ValueError("device support only auto,cpu,mps,cuda or cuda:N")
    if resolved.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Request CUDA,but CUDA unavailable")
        index = torch.cuda.current_device() if resolved.index is None else resolved.index
        if not 0 <= index < torch.cuda.device_count():
            raise ValueError(f"does not exist CUDA Device:{index}")
        return f"cuda:{index}"
    if resolved.type == "mps" and not (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("Request MPS,but MPS unavailable")
    if resolved.index is not None:
        raise ValueError("cpu/mps does not accept device identifiers")
    return resolved.type


def _strict_seed(torch, np, device):
    random.seed(_SEED)
    np.random.seed(_SEED)
    torch.manual_seed(_SEED)
    if device.startswith("cuda"):
        workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if workspace not in {":4096:8", ":16:8"}:
            raise RuntimeError("strict CUDA determinism requirements CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8")
        torch.cuda.manual_seed_all(_SEED)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def _center_fallback(image):
    """P2's largest centered square with exact integer boundaries."""
    w, h = image.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    box = (left, top, left + side, top + side)
    return image.crop(box).resize((_SIZE, _SIZE)), box


def _crop_leaf(image, predictor, pad, np, *, mode="largest", min_area=.05):
    """P2 variant C geometry, plus validation and a degenerate-box safeguard."""
    w, h = image.size
    predictor.set_image(np.array(image))
    masks, scores, _ = predictor.predict(
        point_coords=np.array([[w / 2, h / 2]]),
        point_labels=np.array([1]), multimask_output=True)
    scores = np.asarray(scores)
    if scores.ndim != 1 or scores.size == 0 or not np.isfinite(scores).all():
        raise RuntimeError("SAM returned empty or non-finite scores")
    masks = np.asarray(masks, dtype=bool)
    if masks.shape != (scores.size, h, w):
        raise RuntimeError(f"Unexpected SAM mask shape: {masks.shape}")
    if mode == "largest":
        best = int(np.argmax(masks.sum(axis=(1, 2))))
    elif mode == "best_score":
        best = int(np.argmax(scores))
    else:
        raise ValueError(f"Unknown mask selection mode: {mode}")
    mask = masks[best]
    score = float(scores[best])
    fraction = float(np.count_nonzero(mask) / (w * h))
    ys, xs = np.where(mask)
    if len(xs) == 0:
        crop, box = _center_fallback(image)
        return crop, box, fraction, score, "empty_mask"
    if fraction < min_area:
        crop, box = _center_fallback(image)
        return crop, box, fraction, score, "small_mask"
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    side = min(max(xs.max() - xs.min(), ys.max() - ys.min()) * (1 + 2 * pad), w, h)
    left = min(max(cx - side / 2, 0), w - side)
    top = min(max(cy - side / 2, 0), h - side)
    box = (int(left), int(top), int(left + side), int(top + side))
    if side < 1 or box[2] <= box[0] or box[3] <= box[1]:
        crop, box = _center_fallback(image)
        return crop, box, fraction, score, "degenerate_bbox"
    return image.crop(box).resize((_SIZE, _SIZE)), box, fraction, score, ""


def cache_sam_crops(rows, crop_root, device="auto",
                    model_id="facebook/sam2.1-hiera-tiny", pad=.10, *,
                    mode="largest", min_area=.05, allow_evaluation=False) -> dict:
    """Generate/Resume complete crop cache,Return path,Count,Settings hash and elapsed time for this run.

    Settings changed,Identity conflict and corruption manifest will raise an error,recommend a new directory rather than clearing the old cache.
    source/crop Request records with mismatched hashes will be inferred again;Inference failures will not be disguised as fallback.
    runtime_seconds generate per-image runtime(Contains reading/Hash/Inference/save),Model initialization is counted separately.
    an interruption leaves at most 24 images have not yet entered the recent checkpoint of crop;attempt a final save on abnormal exit,
    unregistered files left by forced termination crop Will be recomputed next time,Will not reuse just because the file exists.
    """
    started = time.perf_counter()
    if type(allow_evaluation) is not bool:
        raise TypeError("allow_evaluation Must be bool,Evaluation must be explicitly passed True")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id Must be a nonempty string")
    if isinstance(pad, bool):
        raise ValueError("pad Must be a finite nonnegative number")
    pad = float(pad)
    if not math.isfinite(pad) or pad < 0:
        raise ValueError("pad Must be a finite nonnegative number")
    if mode not in {"largest", "best_score"}:
        raise ValueError("mode must be 'largest' or 'best_score'")
    if isinstance(min_area, bool):
        raise ValueError("min_area must be a finite number between 0 and 1")
    min_area = float(min_area)
    if not math.isfinite(min_area) or not 0 <= min_area <= 1:
        raise ValueError("min_area must be a finite number between 0 and 1")
    if not isinstance(device, str):
        raise TypeError("device Must be a string")
    root = Path(crop_root).expanduser().resolve()
    normalised = _normalise_rows(rows, root, allow_evaluation)
    _check_leaf_splits(normalised)
    # At any torch CUDA Set up the environment before querying;This function does not install or pre-download anything.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        import numpy as np
        import torch
        import PIL
        from PIL import Image
    except ImportError as exc:
        raise ImportError("Please in notebook Optional installation unit preparation torch,numpy,Pillow And SAM2") from exc
    resolved_device = _resolve_device(torch, device)
    settings = {
        "schema_version": 2,
        "algorithm": "p2_center_positive_square_bbox_v2",
        "model_id": model_id, "device": resolved_device, "seed": _SEED,
        "pad": pad, "output_size": [_SIZE, _SIZE],
        "point_prompt": "(w/2,h/2), label=1", "multimask_output": True,
        "mask_selection": mode,
        "side_formula": "min(max(xmax-xmin,ymax-ymin)*(1+2*pad),w,h)",
        "clamp_formula": "min(max(center-side/2,0),dimension-side); int boundaries",
        "background": "original RGB bbox crop; no mask compositing",
        "fallback": ["empty_mask", "mask_fraction<min_area", "side<1 or zero-area integer bbox"],
        "fallback_crop": "largest centered square; integer floor offsets; Pillow resize",
        "small_mask_threshold": min_area, "exif_transpose": False,
        "resize": "Pillow RGB resize default", "encoding": "lossless PNG; image_id plus .png",
        "inference": "eval; requires_grad=False; torch.inference_mode; no autocast or hard cast",
        "strict_deterministic_algorithms": True, "tf32": False,
        "dependencies": {"torch": str(torch.__version__), "numpy": np.__version__,
                         "Pillow": PIL.__version__, "SAM2": _version("SAM-2", "sam2")},
    }
    settings_sha256 = _settings_hash(settings)
    root.mkdir(parents=True, exist_ok=True)
    settings_path, manifest_path = root / _SETTINGS_NAME, root / _MANIFEST_NAME
    processed = reused = 0
    model_load_runtime = 0.0
    predictor = None
    with _cache_lock(root):
        if settings_path.is_symlink() or manifest_path.is_symlink():
            raise ValueError("The cache control file must not be symlink")
        if settings_path.exists():
            with open(settings_path, encoding="utf-8") as handle:
                stored = json.load(handle)
            if (not isinstance(stored, dict) or set(stored) != {"settings", "settings_sha256"}
                    or stored["settings_sha256"] != _settings_hash(stored["settings"])
                    or stored["settings_sha256"] != settings_sha256):
                raise ValueError("already exists cache settings changed or corrupted;prohibit mixing with stale caches,Please use a new crop_root")
        else:
            if any(path.name != _LOCK_NAME for path in root.iterdir()):
                raise ValueError("crop_root Non-empty but contains no valid settings.json;Please use a new directory")
            envelope = {"settings": settings, "settings_sha256": settings_sha256}
            _atomic_text(settings_path,
                         lambda handle: handle.write(json.dumps(envelope, ensure_ascii=False,
                                                               indent=2, allow_nan=False) + "\n"))
        records = _read_manifest(manifest_path, settings_sha256, root, allow_evaluation)
        incoming = {row["image_id"]: row for row in normalised}
        combined = dict(records)
        combined.update(incoming)
        _check_leaf_splits(combined.values())
        for image_id, cached in records.items():
            if image_id in incoming:
                row = incoming[image_id]
                for field in ("split", "label_id", "leaf_id"):
                    if row[field] != cached[field]:
                        raise ValueError(f"{image_id}: cached {field} Identity change;Please use a new crop_root")
            else:
                source = Path(cached["image_path"])
                crop_path = _safe_destination(root, image_id)
                if (not source.is_file() or source.resolve().is_relative_to(root)
                        or _sha256(source) != cached["source_sha256"]
                        or not crop_path.is_file() or _sha256(crop_path) != cached["crop_sha256"]):
                    raise ValueError(f"Old records not passed in are invalidated:{image_id};Pass it to rebuild or use a new directory")

        dirty = False
        # Even if rows generate a headered file even when empty manifest.
        if not manifest_path.exists():
            _save_manifest(manifest_path, records)
        try:
            for row in normalised:
                per_image_start = time.perf_counter()
                image_id = row["image_id"]
                source = Path(row["image_path"])
                crop_path = _safe_destination(root, image_id)
                source_hash = _sha256(source)
                cached = records.get(image_id)
                if (cached is not None and cached["source_sha256"] == source_hash
                        and cached["settings_sha256"] == settings_sha256
                        and crop_path.is_file() and _sha256(crop_path) == cached["crop_sha256"]):
                    reused += 1
                    if cached["image_path"] != row["image_path"]:
                        cached["image_path"] = row["image_path"]
                        dirty = True
                    continue

                if predictor is None:
                    if resolved_device == "cpu":
                        warnings.warn("Frozen SAM is running on CPU; building the crop cache may be very slow. A GPU is recommended.",
                                      RuntimeWarning, stacklevel=2)
                    try:
                        from sam2.sam2_image_predictor import SAM2ImagePredictor
                    except ImportError as exc:
                        raise ImportError("Please first in notebook install the optional installation components of SAM2;The module will not be installed automatically") from exc
                    _strict_seed(torch, np, resolved_device)
                    model_start = time.perf_counter()
                    predictor = SAM2ImagePredictor.from_pretrained(model_id, device=resolved_device)
                    predictor.model.eval()
                    for parameter in predictor.model.parameters():
                        parameter.requires_grad_(False)
                    model_load_runtime = time.perf_counter() - model_start
                    # Initialization is not the runtime of this chart,Avoid misleading timing from the first run.
                    per_image_start += model_load_runtime

                # P2 directly convert("RGB"),Do not call ImageOps.exif_transpose.
                with Image.open(source) as opened:
                    image = opened.convert("RGB")
                try:
                    with torch.inference_mode():
                        crop, box, fraction, score, fallback = _crop_leaf(
                            image, predictor, pad, np, mode=mode, min_area=min_area)
                    try:
                        # Prevent changes to source files during inference from causing hash does not match the actual input.
                        if _sha256(source) != source_hash:
                            raise RuntimeError(f"Source image changed during inference,This record was not submitted:{source}")
                        crop_hash = _save_crop(crop, crop_path, Image)
                    finally:
                        crop.close()
                    record = dict(row)
                    record.update({
                        "source_sha256": source_hash, "settings_sha256": settings_sha256,
                        "crop_sha256": crop_hash, "bbox": _canonical_json(list(box)),
                        "mask_fraction": repr(fraction), "sam_score": repr(score),
                        "fallback_reason": fallback,
                        "runtime_seconds": f"{time.perf_counter() - per_image_start:.6f}",
                        "source_width": str(image.width), "source_height": str(image.height),
                        "crop_width": str(_SIZE), "crop_height": str(_SIZE),
                        "device": resolved_device, "seed": str(_SEED),
                        "created_at_utc": datetime.now(timezone.utc).isoformat(),
                    })
                finally:
                    image.close()
                records[image_id] = record
                processed += 1
                dirty = True
                if processed % _CHECKPOINT_EVERY == 0:
                    _save_manifest(manifest_path, records)
                    dirty = False
                    print(f"crop cache: generated={processed}, reused={reused}, requested={len(normalised)}",
                          flush=True)
        finally:
            if dirty:
                _save_manifest(manifest_path, records)

        fallback_count = sum(bool(records[row["image_id"]]["fallback_reason"])
                             for row in normalised)
        manifest_total = len(records)
    return {
        "crop_root": str(root), "manifest_path": str(manifest_path),
        "settings_path": str(settings_path), "settings_sha256": settings_sha256,
        "requested": len(normalised), "manifest_total": manifest_total,
        "processed": processed, "reused": reused, "fallback_count": fallback_count,
        "device": resolved_device, "seed": _SEED,
        "model_load_runtime_seconds": model_load_runtime,
        "total_runtime_seconds": time.perf_counter() - started,
    }
