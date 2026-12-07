"""P3 Three-class experiment;Importing this module does not train,Download or access the data.

Both arms must use the same configuration and manifest;SAM Read only the saved frozen crop results.
SAM Cache usage crop_root/(image_id + '.png'),Append a suffix and verify losslessness PNG.
train_arm use only train/dev,does not evaluate automatically test.
evaluate_checkpoint Can be evaluated explicitly test,Invocation permissions are controlled by the main notebook Control.
The first training initialization will be performed by torchvision use the cache or request pretrained weights;Evaluation does not download.
Optional configuration:finetune_from=14,freeze_backbone_bn=True.
The softmax score is not a calibrated true probability of correctness.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import math
import numbers
import os
import platform
import random
import tempfile
import time
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping

import numpy as np
import torch
import torchvision
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

CLASS_NAMES = ["healthy", "early_blight", "late_blight"]
__all__ = ["CLASS_NAMES", "seed_everything", "train_arm", "evaluate_checkpoint", "select_threshold"]

_SCHEMA_VERSION = 1
_DEFAULT_CONFIG = {
    "seed": 539,
    "batch_size": 32,
    "head_epochs": 3,
    "finetune_epochs": 12,
    "patience": 5,
    "head_lr": 1e-3,
    "backbone_lr": 1e-4,
    "weight_decay": 1e-4,
    "num_workers": 0,
    "min_threshold_accuracy": 0.90,
    "min_threshold_coverage": 0.10,
    "min_threshold_accepted": 30,
    "device": "auto",
    "finetune_from": 14,
    "freeze_backbone_bn": True,
}
_PRED_FIELDS = ["image_id", "label_id", "predicted_id", "p0", "p1", "p2", "confidence"]
_HISTORY_FIELDS = [
    "epoch", "phase", "epoch_seed", "train_loss", "train_acc", "dev_loss", "dev_acc",
    "dev_macro_f1", "head_lr", "backbone_lr", "improved", "bad_epochs", "seconds",
]
_CONFIDENCE_NOTE = (
    "Softmax confidence is an uncalibrated model score, not a verified probability "
    "of correctness. Development accepted accuracy does not guarantee test accuracy."
)


def seed_everything(seed: int) -> None:
    """Set random seed;does not claim bitwise identity across devices."""
    seed = _integer(seed, "seed", minimum=0)
    if seed >= 2**32:
        raise ValueError("seed must be smaller than 2**32")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _fraction(value: Any, name: str, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite number")
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1 or (positive and value == 0):
        raise ValueError(f"{name} must be in {'(0, 1]' if positive else '[0, 1]'}")
    return value


def _normalize_config(config: Mapping[str, Any]) -> dict:
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping")
    unknown = set(config) - set(_DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"Unknown config fields: {sorted(unknown)}")
    result = {**_DEFAULT_CONFIG, **dict(config)}
    for key in ("seed", "head_epochs", "finetune_epochs", "num_workers"):
        result[key] = _integer(result[key], key)
    for key in ("batch_size", "patience", "min_threshold_accepted"):
        result[key] = _integer(result[key], key, minimum=1)
    if result["seed"] >= 2**32:
        raise ValueError("seed must be smaller than 2**32")
    if result["head_epochs"] < 1:
        raise ValueError("head_epochs must be >= 1 for head-first training")
    result["finetune_from"] = _integer(result["finetune_from"], "finetune_from", minimum=1)
    if result["finetune_from"] > 18:
        raise ValueError("finetune_from must be in [1, 18]")
    for key in ("head_lr", "backbone_lr", "weight_decay"):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise ValueError(f"{key} must be numeric")
        result[key] = float(value)
        if not math.isfinite(result[key]) or result[key] < 0 or (key != "weight_decay" and result[key] == 0):
            raise ValueError(f"Invalid {key}")
    result["min_threshold_accuracy"] = _fraction(result["min_threshold_accuracy"], "min_threshold_accuracy")
    result["min_threshold_coverage"] = _fraction(result["min_threshold_coverage"], "min_threshold_coverage", positive=True)
    if not isinstance(result["freeze_backbone_bn"], bool):
        raise ValueError("freeze_backbone_bn must be a bool")
    result["device"] = str(result["device"])
    if result["device"] != "auto":
        device = torch.device(result["device"])
        if device.type not in {"cpu", "cuda"}:
            raise ValueError("device must be auto, cpu, cuda, or cuda:<index>")
    return result


def _device(requested: str = "auto") -> torch.device:
    result = torch.device("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else torch.device(requested)
    if result.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if result.type == "cuda" and result.index is not None and result.index >= torch.cuda.device_count():
        raise RuntimeError("Requested CUDA device index is not available")
    return result


def _validate_arm(arm: str) -> None:
    if arm not in {"no_sam", "sam_crop"}:
        raise ValueError("arm must be 'no_sam' or 'sam_crop'")


def _normalize_rows(rows: Iterable[Mapping[str, Any]], expected_split: str | None = None) -> list[dict]:
    result, ids = [], set()
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"Row {index} must be a mapping")
        for key in ("image_id", "image_path", "label_id", "split"):
            if key not in row:
                raise ValueError(f"Row {index} is missing {key}")
        image_id = str(row["image_id"])
        relative = PurePosixPath(image_id)
        if not image_id or "\\" in image_id or relative.is_absolute() or ".." in relative.parts or relative.as_posix() != image_id or len(relative.parts) < 2:
            raise ValueError(f"image_id must be a normalized relative class/file path: {image_id!r}")
        label_id = _integer(row["label_id"], "label_id")
        if label_id >= len(CLASS_NAMES):
            raise ValueError("label_id must be 0, 1, or 2")
        split = str(row["split"])
        if split not in {"train", "dev", "test", "external_test"}:
            raise ValueError(f"Invalid split: {split}")
        if split == 'external_test':
            folders = ['Tomato leaf', 'Tomato Early blight leaf', 'Tomato leaf late blight']
            if len(relative.parts) < 3 or relative.parts[0] != 'test' or relative.parts[1] != folders[label_id]:
                raise ValueError(f'External image_id folder and label_id disagree: {image_id}')
        elif relative.parts[0] != CLASS_NAMES[label_id]:
            raise ValueError(f"image_id class and label_id disagree: {image_id}")
        if expected_split is not None and split != expected_split:
            raise ValueError(f"Expected only {expected_split} rows, found {split}: {image_id}")
        path = Path(row["image_path"]).expanduser()
        if not path.is_absolute():
            raise ValueError(f"image_path must be absolute: {path}")
        if image_id in ids:
            raise ValueError(f"Duplicate image_id: {image_id}")
        ids.add(image_id)
        leaf = row.get("leaf_id")
        if leaf is not None and str(leaf).strip() and str(leaf).lower() != "nan":
            leaf = str(leaf)
        else:
            leaf = None
        result.append({"image_id": image_id, "image_path": str(path.resolve()), "label_id": label_id, "split": split, "leaf_id": leaf})
    if not result:
        raise ValueError("rows must not be empty")
    return sorted(result, key=lambda item: item["image_id"])


def _input_paths(rows: list[dict], arm: str, crop_root: str | Path | None) -> list[Path]:
    _validate_arm(arm)
    if arm == "sam_crop" and crop_root is None:
        raise ValueError("crop_root is required for the sam arm")
    root = Path(crop_root).expanduser().resolve() if arm == "sam_crop" else None
    result, missing = [], []
    for row in rows:
        path = root / (row["image_id"] + ".png") if root is not None else Path(row["image_path"])
        path = path.resolve()
        if root is not None and root not in path.parents:
            raise ValueError(f"Crop path escapes crop_root: {row['image_id']}")
        if not path.is_file():
            missing.append(str(path))
        result.append(path)
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} required input files; no fallback is allowed. Examples: {missing[:5]}")
    if root is not None:
        # prohibit lossy caches with disguised file extensions;does not replace the original suffix.
        for path in result:
            with Image.open(path) as image:
                if image.format != "PNG":
                    raise ValueError(f"SAM cache must be lossless PNG: {path}")
                image.verify()
    return result


def _assert_disjoint(train_rows: list[dict], dev_rows: list[dict]) -> None:
    for key in ("image_id", "image_path", "leaf_id"):
        left = {row[key] for row in train_rows if row[key] is not None}
        right = {row[key] for row in dev_rows if row[key] is not None}
        overlap = left & right
        if overlap:
            raise ValueError(f"train/dev overlap in {key}: {sorted(overlap)[:5]}")
    for name, rows in (("train", train_rows), ("dev", dev_rows)):
        paths = [row["image_path"] for row in rows]
        if len(set(paths)) != len(paths):
            raise ValueError(f"Duplicate image_path within {name}")


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _hash(value: Any) -> str:
    return hashlib.sha256(_json_text(value).encode("utf-8")).hexdigest()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprints(train_rows: list[dict], dev_rows: list[dict], train_paths: list[Path], dev_paths: list[Path], config: dict, arm: str, crop_root: str | Path | None) -> dict:
    split = {"train": _hash(train_rows), "dev": _hash(dev_rows)}
    content = {}
    for name, rows, paths in (("train", train_rows, train_paths), ("dev", dev_rows, dev_paths)):
        content[name] = _hash([{"image_id": row["image_id"], "input_path": str(path), "sha256": _file_hash(path)} for row, path in zip(rows, paths)])
    crop = str(Path(crop_root).expanduser().resolve()) if arm == "sam_crop" else None
    data = _hash({"schema_version": _SCHEMA_VERSION, "class_names": CLASS_NAMES, "config": config, "arm": arm, "crop_root": crop, "split_fingerprints": split, "input_fingerprints": content})
    return {"data_fingerprint": data, "train_fingerprint": split["train"], "dev_fingerprint": split["dev"], "split_fingerprints": split, "split_fingerprint": _hash(split), "input_fingerprints": content}


def _atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _save_json(path: Path, value: Any) -> None:
    _atomic_bytes(path, _json_text(value).encode("utf-8"))


def _save_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    _atomic_bytes(path, stream.getvalue().encode("utf-8"))


def _save_checkpoint(path: Path, checkpoint: dict) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(descriptor)
    try:
        torch.save(checkpoint, temporary)
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _load_checkpoint(path: str | Path) -> dict:
    # load only checkpoints saved by this module and considered trustworthy.
    try:
        result = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError as exc:
        if "weights_only" not in str(exc):
            raise
        result = torch.load(path, map_location="cpu")
    if not isinstance(result, dict) or result.get("schema_version") != _SCHEMA_VERSION:
        raise ValueError("Unsupported checkpoint schema")
    if result.get("class_names") != CLASS_NAMES or result.get("weights_initialization") != "IMAGENET1K_V1":
        raise ValueError("Checkpoint class mapping or initialization does not match")
    return result


def _make_transforms(training: bool):
    operations = [transforms.Resize((224, 224))]
    if training:
        operations += [transforms.RandomHorizontalFlip(), transforms.RandomRotation(10), transforms.ColorJitter(brightness=0.1, contrast=0.1)]
    operations += [transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]
    return transforms.Compose(operations)


class _RowsDataset(Dataset):
    def __init__(self, rows: list[dict], paths: list[Path], training: bool):
        self.rows, self.paths = rows, paths
        self.transform = _make_transforms(training)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, self.rows[index]["label_id"], self.rows[index]["image_id"]


def _seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def _loader(dataset: Dataset, batch_size: int, num_workers: int, shuffle: bool, seed: int, device: torch.device) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, worker_init_fn=_seed_worker, generator=generator, pin_memory=device.type == "cuda", persistent_workers=False, drop_last=False)


def _build_model(pretrained: bool) -> nn.Module:
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    model.classifier[1] = nn.Linear(model.last_channel, len(CLASS_NAMES))
    return model


def _set_phase(model: nn.Module, phase: str, config: dict) -> None:
    for parameter in model.features.parameters():
        parameter.requires_grad_(False)
    if phase == "finetune":
        for parameter in model.features[config["finetune_from"]:].parameters():
            parameter.requires_grad_(True)
    for parameter in model.classifier.parameters():
        parameter.requires_grad_(True)


def _training_mode(model: nn.Module, phase: str, config: dict) -> None:
    model.train()
    if phase == "head":
        model.features.eval()
    else:
        # Statistics for the frozen earlier layers;Can also fix the final segment BN Statistics.
        model.features[:config["finetune_from"]].eval()
        if config["freeze_backbone_bn"]:
            for module in model.features.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()


def _optimizer(model: nn.Module, config: dict):
    # The head state is retained across stages;Frozen parameters have no gradients or weight decay updates.
    return torch.optim.AdamW([
        {"params": list(model.classifier.parameters()), "lr": config["head_lr"], "name": "head"},
        {"params": list(model.features[config["finetune_from"]:].parameters()), "lr": config["backbone_lr"], "name": "backbone"},
    ], weight_decay=config["weight_decay"])


def _class_weights(rows: list[dict]) -> tuple[list[int], list[float]]:
    counts = np.bincount([row["label_id"] for row in rows], minlength=3)
    if np.any(counts == 0):
        raise ValueError("Training rows must contain all three classes for weighted CE")
    return counts.tolist(), (len(rows) / (3.0 * counts)).tolist()


def _metrics(predictions: list[dict]) -> dict:
    true = [item["label_id"] for item in predictions]
    predicted = [item["predicted_id"] for item in predictions]
    labels = list(range(3))
    recall = recall_score(true, predicted, labels=labels, average=None, zero_division=0)
    support = np.bincount(true, minlength=3)
    return {
        "accuracy": float(accuracy_score(true, predicted)),
        "macro_f1": float(f1_score(true, predicted, labels=labels, average="macro", zero_division=0)),
        "per_class_recall": {name: float(recall[index]) for index, name in enumerate(CLASS_NAMES)},
        "support": {name: int(support[index]) for index, name in enumerate(CLASS_NAMES)},
        "confusion_matrix": confusion_matrix(true, predicted, labels=labels).tolist(),
        "n": len(predictions),
    }


def _predict(model: nn.Module, loader: DataLoader, device: torch.device, class_weights: torch.Tensor | None = None) -> tuple[dict, list[dict], float | None]:
    model.eval()
    predictions, total_loss, denominator = [], 0.0, 0.0
    with torch.inference_mode():
        for images, labels, ids in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite evaluation logits")
            if class_weights is not None:
                total_loss += float(nn.functional.cross_entropy(logits, labels, weight=class_weights, reduction="sum").item())
                denominator += float(class_weights[labels].sum().item())
            probabilities = logits.softmax(dim=1).cpu().numpy()
            for image_id, label, scores in zip(ids, labels.cpu().tolist(), probabilities):
                predicted_id = int(np.argmax(scores))
                predictions.append({"image_id": image_id, "label_id": int(label), "predicted_id": predicted_id, "p0": float(scores[0]), "p1": float(scores[1]), "p2": float(scores[2]), "confidence": float(scores[predicted_id])})
    return _metrics(predictions), predictions, total_loss / denominator if denominator > 0 else None


def select_threshold(predictions, min_accuracy=0.90, min_coverage=0.10, min_accepted=30) -> dict:
    """dev Select the feasible threshold with the highest coverage on;accept the entire group with the same score."""
    min_accuracy = _fraction(min_accuracy, "min_accuracy")
    min_coverage = _fraction(min_coverage, "min_coverage", positive=True)
    min_accepted = _integer(min_accepted, "min_accepted", minimum=1)
    predictions = list(predictions)
    n = len(predictions)
    effective_min = min(min_accepted, n)
    policy = {
        "threshold": None, "status": "no_feasible_threshold", "n": n,
        "min_accuracy": min_accuracy, "min_coverage": min_coverage,
        "requested_min_accepted": min_accepted, "effective_min_accepted": effective_min,
        "required_accepted": max(effective_min, math.ceil(min_coverage * n)),
        "accepted": 0, "accepted_correct": 0, "coverage": 0.0, "accepted_accuracy": None,
        "comparison": "confidence >= threshold", "selection_split": "dev",
        "selection_rule": "maximum_coverage_then_lowest_threshold",
        "confidence_note": _CONFIDENCE_NOTE,
    }
    if not n:
        return policy
    scores, correct = [], []
    for row in predictions:
        score = _fraction(row["confidence"], "confidence")
        label = _integer(row["label_id"], "label_id")
        predicted = _integer(row["predicted_id"], "predicted_id")
        if label > 2 or predicted > 2:
            raise ValueError("Prediction labels must be 0, 1, or 2")
        if all(f"p{index}" in row for index in range(3)):
            probabilities = [_fraction(row[f"p{index}"], f"p{index}") for index in range(3)]
            if not math.isclose(sum(probabilities), 1.0, abs_tol=1e-5) or not math.isclose(score, max(probabilities), abs_tol=1e-6) or predicted != int(np.argmax(probabilities)):
                raise ValueError("Prediction probability fields are inconsistent")
        scores.append(score)
        correct.append(int(label == predicted))
    order = np.argsort(-np.asarray(scores), kind="stable")
    sorted_scores = np.asarray(scores)[order]
    cumulative = np.cumsum(np.asarray(correct, dtype=np.int64)[order])
    ends = np.flatnonzero(np.r_[sorted_scores[:-1] != sorted_scores[1:], True])
    policy["candidate_count"] = int(len(ends))
    for index in ends:
        accepted = int(index + 1)
        accepted_correct = int(cumulative[index])
        accuracy = accepted_correct / accepted
        coverage = accepted / n
        if accepted >= policy["required_accepted"] and coverage >= min_coverage and accuracy >= min_accuracy:
            # Iteration order goes from high threshold to low threshold;Maximum coverage by the last feasible item.
            policy.update(threshold=float(sorted_scores[index]), status="selected", accepted=accepted, accepted_correct=accepted_correct, coverage=float(coverage), accepted_accuracy=float(accuracy))
    return policy


def _applied_threshold(predictions: list[dict], threshold: float | None) -> dict:
    n = len(predictions)
    if threshold is None:
        return {"threshold": None, "status": "disabled", "n": n, "accepted": 0, "accepted_correct": 0, "coverage": 0.0, "accepted_accuracy": None, "confidence_note": _CONFIDENCE_NOTE}
    threshold = _fraction(threshold, "threshold")
    accepted = [row for row in predictions if row["confidence"] >= threshold]
    correct = sum(row["label_id"] == row["predicted_id"] for row in accepted)
    return {"threshold": threshold, "status": "applied", "n": n, "accepted": len(accepted), "accepted_correct": int(correct), "coverage": len(accepted) / n if n else 0.0, "accepted_accuracy": correct / len(accepted) if accepted else None, "comparison": "confidence >= threshold", "confidence_note": _CONFIDENCE_NOTE}


def _save_figure(path: Path, figure) -> None:
    stream = io.BytesIO()
    figure.savefig(stream, format="png", dpi=160, bbox_inches="tight")
    _atomic_bytes(path, stream.getvalue())


def _confusion_plot(metrics: dict, path: Path) -> None:
    # plot only from actual inference results.
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    figure = Figure(figsize=(5.8, 5.0))
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    matrix = np.asarray(metrics["confusion_matrix"])
    image = axes.imshow(matrix, cmap="Blues", vmin=0)
    figure.colorbar(image, ax=axes)
    axes.set(xticks=range(3), yticks=range(3), xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, xlabel="Predicted class", ylabel="True class", title="Confusion matrix")
    axes.tick_params(axis="x", rotation=25)
    for i in range(3):
        for j in range(3):
            axes.text(j, i, str(matrix[i, j]), ha="center", va="center", color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    _save_figure(path, figure)


def _history_plot(history: list[dict], path: Path) -> None:
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    figure = Figure(figsize=(10, 4))
    FigureCanvasAgg(figure)
    left, right = figure.subplots(1, 2)
    epochs = [row["epoch"] for row in history]
    left.plot(epochs, [row["train_loss"] for row in history], label="train weighted CE")
    left.plot(epochs, [row["dev_loss"] for row in history], label="dev weighted CE")
    left.set(xlabel="Epoch", ylabel="Loss", title="Loss history")
    right.plot(epochs, [row["train_acc"] for row in history], label="train accuracy")
    right.plot(epochs, [row["dev_acc"] for row in history], label="dev accuracy")
    right.plot(epochs, [row["dev_macro_f1"] for row in history], label="dev macro-F1")
    right.set(xlabel="Epoch", ylabel="Score", ylim=(0, 1), title="Score history")
    for axes in (left, right):
        axes.legend(fontsize=8)
        axes.grid(alpha=0.2)
    figure.tight_layout()
    _save_figure(path, figure)


def _cpu_copy(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_copy(item) for item in value)
    return copy.deepcopy(value)


def _metadata(config: dict, arm: str, fingerprints: dict, class_counts: list[int], class_weights: list[float], device: torch.device) -> dict:
    return {
        "schema_version": _SCHEMA_VERSION, "arm": arm, "class_names": CLASS_NAMES.copy(),
        "architecture": "mobilenet_v2", "weights_initialization": "IMAGENET1K_V1",
        "config": config, **fingerprints, "train_class_counts": class_counts,
        "class_weights": class_weights, "class_weight_source": "train_only",
        "sam_frozen": True, "sam_used": arm == "sam_crop", "threshold": None,
        "sam_cache_path_policy": "crop_root/(image_id + '.png')",
        "sam_cache_format": "lossless_png",
        "threshold_policy": None, "requested_epoch_budget": config["head_epochs"] + config["finetune_epochs"],
        "checkpoint_selection": "dev_macro_f1_strict_improvement",
        "early_stopping_policy": "reset_patience_at_finetune_start_keep_global_best",
        "reproducibility": "same_seed_recipe_and_epoch_seed_not_strict_gpu_bitwise",
        "environment": {"python": platform.python_version(), "torch": str(torch.__version__), "torchvision": str(torchvision.__version__), "numpy": str(np.__version__), "device": str(device)},
    }


def train_arm(train_rows, dev_rows, run_dir, config, arm="no_sam", crop_root=None, resume=False) -> dict:
    """Train single-arm;Return upon completion summary.Resume only from last continue at the turn boundary of."""
    _validate_arm(arm)
    if not isinstance(resume, bool):
        raise ValueError("resume must be a bool")
    config = _normalize_config(config)
    train_rows = _normalize_rows(train_rows, expected_split="train")
    dev_rows = _normalize_rows(dev_rows, expected_split="dev")
    _assert_disjoint(train_rows, dev_rows)
    train_paths = _input_paths(train_rows, arm, crop_root)
    dev_paths = _input_paths(dev_rows, arm, crop_root)
    class_counts, weights = _class_weights(train_rows)
    fingerprints = _fingerprints(train_rows, dev_rows, train_paths, dev_paths, config, arm, crop_root)
    directory = Path(run_dir).expanduser().resolve()
    if not resume and directory.exists() and any(directory.iterdir()):
        raise FileExistsError("run_dir is not empty; use a new directory or resume=True")
    directory.mkdir(parents=True, exist_ok=True)
    # Default resume=True should also support running with an initially empty directory;Still refuse to overwrite a non-empty incomplete directory.
    if resume and not any(directory.iterdir()):
        resume = False
    last_path, best_path = directory / "last.pt", directory / "best.pt"
    summary_path = directory / "summary.json"
    if resume:
        if not last_path.is_file() or not (directory / "config.json").is_file():
            raise FileNotFoundError("resume requires last.pt and config.json")
        last = _load_checkpoint(last_path)
        saved_config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if saved_config != config or last.get("data_fingerprint") != fingerprints["data_fingerprint"] or last.get("arm") != arm:
            raise ValueError("Resume rejected: config, rows, arm, paths, or input content changed")
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if not last.get("training_complete") or summary.get("status") != "completed" or summary.get("data_fingerprint") != fingerprints["data_fingerprint"]:
                raise ValueError("Completed summary and last checkpoint disagree")
            return summary
    else:
        last = None
        _save_json(directory / "config.json", config)
    device = _device(config["device"])
    seed_everything(config["seed"])
    # Resume and evaluation never request pretrained weights.
    model = _build_model(pretrained=not resume).to(device)
    optimizer = _optimizer(model, config)
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    train_dataset = _RowsDataset(train_rows, train_paths, training=True)
    dev_dataset = _RowsDataset(dev_rows, dev_paths, training=False)
    metadata = _metadata(config, arm, fingerprints, class_counts, weights, device)
    if last is None:
        last = {**metadata, "model_state_dict": _cpu_copy(model.state_dict()), "optimizer_state_dict": _cpu_copy(optimizer.state_dict()), "epoch": 0, "next_epoch": 0, "phase": "head", "best_epoch": None, "best_macro_f1": None, "best_snapshot": None, "history": [], "early_stopping_state": {"bad_epochs": 0, "stopped": False}, "training_complete": False, "stop_reason": None}
        _save_checkpoint(last_path, last)
    else:
        model.load_state_dict(last["model_state_dict"], strict=True)
        optimizer.load_state_dict(last["optimizer_state_dict"])
        # last Is the submission point,repair those not synchronized when interrupted best/history.
        if last.get("best_snapshot") is not None:
            _save_checkpoint(best_path, last["best_snapshot"])
        _save_csv(directory / "history.csv", last["history"], _HISTORY_FIELDS)
    history = list(last["history"])
    best_snapshot = last["best_snapshot"]
    best_f1 = last["best_macro_f1"]
    best_epoch = last["best_epoch"]
    bad_epochs = int(last["early_stopping_state"]["bad_epochs"])
    budget = config["head_epochs"] + config["finetune_epochs"]
    start_epoch = _integer(last["next_epoch"], "next_epoch")
    if start_epoch > budget or start_epoch != len(history):
        raise ValueError("Checkpoint next_epoch/history is inconsistent")
    if not last["training_complete"]:
        for epoch_index in range(start_epoch, budget):
            phase = "head" if epoch_index < config["head_epochs"] else "finetune"
            if phase == "finetune" and epoch_index == config["head_epochs"]:
                bad_epochs = 0
            epoch_seed = (config["seed"] + epoch_index) % (2**32)
            seed_everything(epoch_seed)
            _set_phase(model, phase, config)
            _training_mode(model, phase, config)
            train_loader = _loader(train_dataset, config["batch_size"], config["num_workers"], True, epoch_seed, device)
            dev_loader = _loader(dev_dataset, config["batch_size"], config["num_workers"], False, epoch_seed, device)
            print(f"[{arm}] epoch={epoch_index + 1}/{budget} phase={phase} epoch_seed={epoch_seed}", flush=True)
            started = time.monotonic()
            numerator, denominator, correct, total = 0.0, 0.0, 0, 0
            for images, labels, _ in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss_sum = nn.functional.cross_entropy(logits, labels, weight=class_weights, reduction="sum")
                batch_denominator = class_weights[labels].sum()
                loss = loss_sum / batch_denominator
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss; last committed epoch remains resumable")
                loss.backward()
                optimizer.step()
                numerator += float(loss_sum.item())
                denominator += float(batch_denominator.item())
                correct += int((logits.argmax(1) == labels).sum().item())
                total += int(labels.numel())
            dev_metrics, _, dev_loss = _predict(model, dev_loader, device, class_weights)
            improved = best_f1 is None or dev_metrics["macro_f1"] > best_f1
            if improved:
                best_f1, best_epoch, bad_epochs = dev_metrics["macro_f1"], epoch_index + 1, 0
            else:
                bad_epochs += 1
            can_stop = phase == "finetune" or config["finetune_epochs"] == 0
            stopped = can_stop and bad_epochs >= config["patience"]
            complete = stopped or epoch_index + 1 == budget
            stop_reason = "early_stopping" if stopped else "epoch_budget_exhausted" if complete else None
            history.append({"epoch": epoch_index + 1, "phase": phase, "epoch_seed": epoch_seed, "train_loss": numerator / denominator, "train_acc": correct / total, "dev_loss": dev_loss, "dev_acc": dev_metrics["accuracy"], "dev_macro_f1": dev_metrics["macro_f1"], "head_lr": config["head_lr"], "backbone_lr": config["backbone_lr"] if phase == "finetune" else 0.0, "improved": bool(improved), "bad_epochs": bad_epochs, "seconds": time.monotonic() - started})
            snapshot = {**metadata, "model_state_dict": _cpu_copy(model.state_dict()), "optimizer_state_dict": _cpu_copy(optimizer.state_dict()), "epoch": epoch_index + 1, "next_epoch": epoch_index + 1, "phase": phase, "best_epoch": best_epoch, "best_macro_f1": best_f1, "history": copy.deepcopy(history), "early_stopping_state": {"bad_epochs": bad_epochs, "stopped": bool(stopped)}, "training_complete": bool(complete), "stop_reason": stop_reason, "dev_metrics": dev_metrics}
            if improved:
                best_snapshot = _cpu_copy(snapshot)
            last = {**snapshot, "best_snapshot": best_snapshot}
            # Atomic commit last;best And CSV Can be recovered from this commit.
            _save_checkpoint(last_path, last)
            if improved:
                _save_checkpoint(best_path, best_snapshot)
            _save_csv(directory / "history.csv", history, _HISTORY_FIELDS)
            print(f"[{arm}] epoch={epoch_index + 1} train_loss={numerator / denominator:.4f} train_acc={correct / total:.4f} dev_acc={dev_metrics['accuracy']:.4f} dev_macro_f1={dev_metrics['macro_f1']:.4f} best_epoch={best_epoch} bad_epochs={bad_epochs}", flush=True)
            if complete:
                break
    if best_snapshot is None:
        raise RuntimeError("No completed dev checkpoint is available")
    model.load_state_dict(best_snapshot["model_state_dict"], strict=True)
    final_loader = _loader(dev_dataset, config["batch_size"], config["num_workers"], False, config["seed"], device)
    dev_metrics, predictions, _ = _predict(model, final_loader, device)
    policy = select_threshold(predictions, config["min_threshold_accuracy"], config["min_threshold_coverage"], config["min_threshold_accepted"])
    _save_csv(directory / "dev_predictions.csv", predictions, _PRED_FIELDS)
    _save_json(directory / "dev_metrics.json", dev_metrics)
    _confusion_plot(dev_metrics, directory / "confusion.png")
    _history_plot(history, directory / "history.png")
    best_snapshot["threshold"], best_snapshot["threshold_policy"] = policy["threshold"], policy
    best_snapshot["dev_metrics"] = dev_metrics
    last["threshold"], last["threshold_policy"] = policy["threshold"], policy
    last["best_snapshot"] = best_snapshot
    _save_checkpoint(last_path, last)
    _save_checkpoint(best_path, best_snapshot)
    summary = {
        "status": "completed", "arm": arm, "class_names": CLASS_NAMES.copy(), "config": config,
        **fingerprints, "weights_initialization": "IMAGENET1K_V1", "trained_n": len(train_rows),
        "train_n": len(train_rows), "dev_n": len(dev_rows), "train_class_counts": class_counts, "class_weights": weights,
        "class_weight_source": "train_only", "best_epoch": best_epoch, "best_dev_macro_f1": dev_metrics["macro_f1"],
        "metrics": dev_metrics, "dev_metrics": dev_metrics, "checkpoint_path": str(best_path),
        "requested_epoch_budget": budget, "epochs_completed": len(history),
        "head_epochs_completed": sum(row["phase"] == "head" for row in history),
        "finetune_epochs_completed": sum(row["phase"] == "finetune" for row in history),
        "stop_reason": last["stop_reason"], "early_stopping_policy": metadata["early_stopping_policy"],
        "early_stopping_state": last["early_stopping_state"], "threshold": policy["threshold"],
        "threshold_policy": policy, "coverage": policy["coverage"], "accepted": policy["accepted"],
        "accepted_accuracy": policy["accepted_accuracy"], "confidence_note": _CONFIDENCE_NOTE,
        "sam_frozen": True, "sam_used": arm == "sam_crop", "final_test_enabled": False,
        "sam_cache_path_policy": "crop_root/(image_id + '.png')", "sam_cache_format": "lossless_png",
        "test_evaluated": False, "reproducibility": metadata["reproducibility"],
        "environment": metadata["environment"],
        "artifacts": {name: str(directory / name) for name in ("config.json", "history.csv", "best.pt", "last.pt", "dev_predictions.csv", "dev_metrics.json", "confusion.png", "history.png", "summary.json")},
    }
    # summary Final submission;If an interruption occurs resume Redo only the final inference.
    _save_json(summary_path, summary)
    return summary


def evaluate_checkpoint(checkpoint_path, rows, output_dir, arm="no_sam", crop_root=None, batch_size=32, threshold=None) -> dict:
    """Inference only;Do not modify the checkpoint,and do not select the threshold from evaluation labels."""
    _validate_arm(arm)
    batch_size = _integer(batch_size, "batch_size", minimum=1)
    if threshold is not None:
        threshold = _fraction(threshold, "threshold")
    rows = _normalize_rows(rows)
    splits = sorted({row["split"] for row in rows})
    if len(splits) != 1:
        raise ValueError("Evaluation rows must belong to one split")
    paths = _input_paths(rows, arm, crop_root)
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    checkpoint = _load_checkpoint(checkpoint_path)
    if checkpoint.get("arm") != arm:
        raise ValueError("Evaluation arm does not match the checkpoint")
    directory = Path(output_dir).expanduser().resolve()
    if directory == checkpoint_path.parent:
        raise ValueError("Use a separate evaluation output_dir; training artifacts must not be overwritten")
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError("Evaluation output_dir must be empty to prevent stale or overwritten results")
    directory.mkdir(parents=True, exist_ok=True)
    device = _device("auto")
    # weights=None Restore parameters afterward,offline evaluation does not download.
    model = _build_model(pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    loader = _loader(_RowsDataset(rows, paths, training=False), batch_size, 0, False, checkpoint["config"]["seed"], device)
    metrics, predictions, _ = _predict(model, loader, device)
    policy = _applied_threshold(predictions, threshold)
    # None Explicitly disable abstention,Do not implicitly adopt dev Threshold.
    if threshold is not None:
        for row in predictions:
            row["accepted"] = row["confidence"] >= threshold
    fields = _PRED_FIELDS + (["accepted"] if threshold is not None else [])
    _save_csv(directory / "predictions.csv", predictions, fields)
    _save_json(directory / "metrics.json", metrics)
    _confusion_plot(metrics, directory / "confusion.png")
    result = {
        "metrics": metrics, "predictions": predictions, "arm": arm, "split": splits[0],
        "threshold_metrics": {"coverage": policy["coverage"], "accepted_accuracy": policy["accepted_accuracy"], "accepted_n": policy["accepted"], "total_n": policy["n"]},
        "threshold": threshold, "threshold_policy": policy, "coverage": policy["coverage"],
        "accepted": policy["accepted"], "accepted_accuracy": policy["accepted_accuracy"],
        "checkpoint_path": str(checkpoint_path), "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_dev_threshold": checkpoint.get("threshold"), "split_fingerprint": _hash(rows),
        "class_names": CLASS_NAMES.copy(), "confidence_note": _CONFIDENCE_NOTE,
        "artifacts": {name: str(directory / name) for name in ("predictions.csv", "metrics.json", "confusion.png", "evaluation_summary.json")},
    }
    _save_json(directory / "evaluation_summary.json", {key: value for key, value in result.items() if key != "predictions"})
    return result
