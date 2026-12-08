"""Offline supervised RAVEN vision training utilities.

Training produces a candidate artifact only. This module never modifies the
runtime model selection or promotes a checkpoint to an active vehicle policy.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any


# Mask IDs are part of the data contract. 255 is reserved as ignore/unlabeled.
CLASS_NAMES = (
    "background",
    "drivable_surface",
    "road_boundary",
    "static_obstacle",
    "dynamic_obstacle",
    "person",
    "vehicle",
)
IGNORE_INDEX = 255
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
SPLITS = ("train", "val", "test")


def validate_dataset(dataset_root: str | Path) -> dict[str, Any]:
    """Validate paired RGB images and single-channel class-index masks.

    Expected layout: images/{train,val,test}/<id>.<ext> and
    masks/{train,val,test}/<id>.png. Filenames should encode their drive or
    recording sequence first, for example ``campusA_run03__front__000124``;
    sequence leakage between splits is rejected.
    """
    root = Path(dataset_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    try:
        import numpy as np
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Dataset validation needs numpy and Pillow; install requirements.txt") from exc

    report: dict[str, Any] = {"dataset_root": str(root), "class_names": list(CLASS_NAMES), "ignore_index": IGNORE_INDEX, "splits": {}}
    seen_sequences: dict[str, str] = {}
    for split in SPLITS:
        image_dir, mask_dir = root / "images" / split, root / "masks" / split
        if not image_dir.is_dir() or not mask_dir.is_dir():
            raise ValueError(f"Missing split directories: {image_dir} and/or {mask_dir}")
        images = {p.stem: p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS}
        masks = {p.stem: p for p in mask_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"}
        if not images:
            raise ValueError(f"No supported images found in {image_dir}")
        missing_masks, missing_images = sorted(images.keys() - masks.keys()), sorted(masks.keys() - images.keys())
        if missing_masks or missing_images:
            raise ValueError(f"Unpaired {split} samples: missing_masks={missing_masks[:8]}, missing_images={missing_images[:8]}")
        pixel_counts = [0] * len(CLASS_NAMES)
        ignored_pixels = 0
        samples = []
        for stem in sorted(images):
            sequence = stem.split("__", 1)[0]
            previous = seen_sequences.setdefault(sequence, split)
            if previous != split:
                raise ValueError(f"Sequence leakage: {sequence!r} appears in {previous} and {split}")
            with Image.open(images[stem]) as image:
                if image.mode not in {"RGB", "RGBA"}:
                    raise ValueError(f"Image must be RGB/RGBA: {images[stem]} (mode={image.mode})")
                image_size = image.size
            with Image.open(masks[stem]) as mask_image:
                mask = np.asarray(mask_image)
            if mask.ndim != 2:
                raise ValueError(f"Mask must be a single-channel class-ID PNG: {masks[stem]}")
            if mask.shape[::-1] != image_size:
                raise ValueError(f"Image/mask size mismatch for {stem}: image={image_size}, mask={mask.shape[::-1]}")
            ids = set(int(v) for v in np.unique(mask))
            invalid = ids - set(range(len(CLASS_NAMES))) - {IGNORE_INDEX}
            if invalid:
                raise ValueError(f"Unknown mask IDs {sorted(invalid)} in {masks[stem]}; allowed IDs are 0..{len(CLASS_NAMES)-1} and 255")
            for class_id in range(len(CLASS_NAMES)):
                pixel_counts[class_id] += int(np.count_nonzero(mask == class_id))
            ignored_pixels += int(np.count_nonzero(mask == IGNORE_INDEX))
            samples.append({"id": stem, "image": str(images[stem]), "mask": str(masks[stem])})
        report["splits"][split] = {"sample_count": len(samples), "samples": samples, "pixel_counts": dict(zip(CLASS_NAMES, pixel_counts)), "ignored_pixels": ignored_pixels}
    if not report["splits"]["val"]["sample_count"] or not report["splits"]["test"]["sample_count"]:
        raise ValueError("Validation and test splits must both contain samples")
    return report


def _torch_dependencies():
    try:
        import numpy as np
        import torch
        import torch.nn.functional as F
        from PIL import Image
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
    except ImportError as exc:
        raise RuntimeError("Training needs torch, transformers, numpy and Pillow. Install requirements.txt or run the Colab notebook setup cell.") from exc
    return np, torch, F, Image, SegformerForSemanticSegmentation, SegformerImageProcessor


def _confusion_matrix(prediction, target, num_classes: int, torch):
    valid = (target >= 0) & (target < num_classes)
    encoded = target[valid].to(torch.int64) * num_classes + prediction[valid].to(torch.int64)
    return torch.bincount(encoded, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def evaluate_model(model, processor, dataset_root: str | Path, split: str = "val", *, batch_size: int = 4, image_size: int = 512, device: str | None = None) -> dict[str, Any]:
    """Evaluate pixel metrics with nearest-neighbour label resizing."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    np, torch, F, Image, _, _ = _torch_dependencies()
    root = Path(dataset_root)
    image_paths = sorted(p for p in (root / "images" / split).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not image_paths:
        raise ValueError(f"No images found for split {split}")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    confusion = torch.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=torch.int64)
    with torch.inference_mode():
        for start in range(0, len(image_paths), batch_size):
            paths = image_paths[start:start + batch_size]
            images, labels = [], []
            for image_path in paths:
                with Image.open(image_path) as image:
                    rgb = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
                with Image.open(root / "masks" / split / f"{image_path.stem}.png") as mask_image:
                    mask = mask_image.resize((image_size, image_size), Image.Resampling.NEAREST)
                    labels.append(np.asarray(mask, dtype=np.int64))
                images.append(np.asarray(rgb))
            pixels = processor(images=images, return_tensors="pt").pixel_values.to(device)
            logits = model(pixel_values=pixels).logits
            logits = F.interpolate(logits, size=(image_size, image_size), mode="bilinear", align_corners=False)
            pred = logits.argmax(dim=1).cpu()
            target = torch.as_tensor(np.stack(labels), dtype=torch.int64)
            valid = target != IGNORE_INDEX
            confusion += _confusion_matrix(pred, target, len(CLASS_NAMES), torch)
    matrix = confusion.cpu().numpy()
    tp = matrix.diagonal().astype(float)
    union = matrix.sum(0) + matrix.sum(1) - tp
    iou = [float(tp[i] / union[i]) if union[i] else None for i in range(len(CLASS_NAMES))]
    active_iou = [iou[i] for i in range(1, len(iou)) if iou[i] is not None]
    total = int(matrix.sum())
    return {
        "split": split,
        "sample_count": len(image_paths),
        "pixel_accuracy": float(tp.sum() / max(total, 1)),
        "mean_iou_excluding_background": float(sum(active_iou) / max(len(active_iou), 1)),
        "per_class_iou": dict(zip(CLASS_NAMES, iou)),
        "confusion_matrix_rows_true_cols_pred": matrix.tolist(),
        "ignore_index": IGNORE_INDEX,
    }


def train_model(dataset_root: str | Path, output_root: str | Path, *, base_model: str = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024", epochs: int = 5, batch_size: int = 4, learning_rate: float = 5e-5, image_size: int = 512, max_train_samples: int | None = None, device: str | None = None, seed: int = 42) -> dict[str, Any]:
    """Fine-tune SegFormer for RAVEN classes and save a versioned candidate.

    This is an offline experiment. The returned candidate is not activated,
    exported to hardware, or selected by the runtime perception node.
    """
    if epochs < 1 or batch_size < 1 or image_size < 64 or learning_rate <= 0:
        raise ValueError("epochs/batch_size must be positive, image_size >= 64 and learning_rate > 0")
    dataset = validate_dataset(dataset_root)
    fingerprint = dataset_fingerprint(dataset)
    np, torch, F, Image, Model, Processor = _torch_dependencies()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    np.random.seed(int(seed))
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no CUDA-enabled PyTorch runtime is available")
    id2label = {i: name for i, name in enumerate(CLASS_NAMES)}
    label2id = {name: i for i, name in id2label.items()}
    processor = Processor.from_pretrained(base_model)
    model = Model.from_pretrained(base_model, num_labels=len(CLASS_NAMES), id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    train_paths = [Path(sample["image"]) for sample in dataset["splits"]["train"]["samples"]]
    if max_train_samples:
        train_paths = train_paths[:max_train_samples]
    if not train_paths:
        raise ValueError("Training split is empty")
    output_root = Path(output_root)
    version = time.strftime("raven-segformer-%Y%m%d-%H%M%S", time.gmtime())
    candidate = output_root / "candidates" / version
    candidate.mkdir(parents=True, exist_ok=False)
    best_score = -math.inf
    epoch_history = []
    try:
        for epoch in range(epochs):
            model.train()
            order = torch.randperm(len(train_paths)).tolist()
            losses = []
            for start in range(0, len(order), batch_size):
                paths = [train_paths[order[i]] for i in range(start, min(start + batch_size, len(order)))]
                images, labels = [], []
                for image_path in paths:
                    with Image.open(image_path) as image:
                        rgb = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
                    mask_path = Path(dataset_root) / "masks" / "train" / f"{image_path.stem}.png"
                    with Image.open(mask_path) as mask_image:
                        mask = mask_image.resize((image_size, image_size), Image.Resampling.NEAREST)
                    images.append(np.asarray(rgb))
                    labels.append(np.asarray(mask, dtype=np.int64))
                pixel_values = processor(images=images, return_tensors="pt").pixel_values.to(device)
                label_batch = torch.as_tensor(np.stack(labels), dtype=torch.long, device=device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(pixel_values=pixel_values).logits
                logits = F.interpolate(logits, size=label_batch.shape[-2:], mode="bilinear", align_corners=False)
                loss = F.cross_entropy(logits, label_batch, ignore_index=IGNORE_INDEX)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss; inspect masks and learning rate")
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            metrics = evaluate_model(model, processor, dataset_root, "val", batch_size=batch_size, image_size=image_size, device=device)
            epoch_result = {"epoch": epoch + 1, "mean_train_loss": sum(losses) / max(len(losses), 1), "validation": metrics}
            epoch_history.append(epoch_result)
            score = metrics["mean_iou_excluding_background"]
            if score > best_score:
                best_score = score
                model.save_pretrained(candidate)
                processor.save_pretrained(candidate)
                (candidate / "training_history.json").write_text(json.dumps(epoch_history, indent=2), encoding="utf-8")
        # Reload the best checkpoint before the held-out test evaluation.
        best_model = Model.from_pretrained(candidate).to(device).eval()
        test_metrics = evaluate_model(best_model, processor, dataset_root, "test", batch_size=batch_size, image_size=image_size, device=device)
        metadata = {
            "artifact_type": "offline_candidate_not_deployed",
            "version": version,
            "base_model": base_model,
            "class_names": list(CLASS_NAMES),
            "ignore_index": IGNORE_INDEX,
            "epochs_requested": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "image_size": image_size,
            "device": device,
            "seed": int(seed),
            "dataset_counts": {name: values["sample_count"] for name, values in dataset["splits"].items()},
            "dataset_fingerprint_sha256": fingerprint,
            "best_validation_mean_iou_excluding_background": best_score,
            "test_metrics": test_metrics,
            "safety_note": "Candidate only. Requires independent review, safety regression tests and explicit promotion; never updates active runtime weights.",
        }
        (candidate / "raven_candidate_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return {"candidate_dir": str(candidate), "metadata": metadata, "history": epoch_history}
    except Exception:
        # Preserve diagnostics for review; failed or partial candidates are not activated.
        raise


def dataset_fingerprint(report: dict[str, Any]) -> str:
    """Stable digest of sample IDs and mask bytes for experiment traceability."""
    digest = hashlib.sha256()
    for split in SPLITS:
        for sample in report["splits"][split]["samples"]:
            digest.update(split.encode("utf-8"))
            digest.update(sample["id"].encode("utf-8"))
            with open(sample["mask"], "rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
    return digest.hexdigest()
