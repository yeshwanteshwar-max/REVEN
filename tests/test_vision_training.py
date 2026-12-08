import numpy as np
import pytest
from PIL import Image

from raven_learning.vision_training import CLASS_NAMES, dataset_fingerprint, validate_dataset


def _write_sample(root, split, sequence, sample="000001", mask_id=1):
    stem = f"{sequence}__front__{sample}"
    image_dir, mask_dir = root / "images" / split, root / "masks" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((8, 10, 3), dtype=np.uint8), "RGB").save(image_dir / f"{stem}.jpg")
    Image.fromarray(np.full((8, 10), mask_id, dtype=np.uint8), "L").save(mask_dir / f"{stem}.png")


def _complete_dataset(root):
    for split, sequence in (("train", "runA"), ("val", "runB"), ("test", "runC")):
        _write_sample(root, split, sequence)


def test_validate_dataset_checks_pairs_classes_and_sequence_splits(tmp_path):
    _complete_dataset(tmp_path)
    report = validate_dataset(tmp_path)
    assert report["class_names"] == list(CLASS_NAMES)
    assert {key: value["sample_count"] for key, value in report["splits"].items()} == {"train": 1, "val": 1, "test": 1}
    assert len(dataset_fingerprint(report)) == 64


def test_validate_dataset_rejects_sequence_leakage(tmp_path):
    _complete_dataset(tmp_path)
    _write_sample(tmp_path, "val", "runA", sample="000002")
    with pytest.raises(ValueError, match="Sequence leakage"):
        validate_dataset(tmp_path)


def test_validate_dataset_rejects_unknown_mask_label(tmp_path):
    _write_sample(tmp_path, "train", "runA", mask_id=250)
    _write_sample(tmp_path, "val", "runB")
    _write_sample(tmp_path, "test", "runC")
    with pytest.raises(ValueError, match="Unknown mask IDs"):
        validate_dataset(tmp_path)


def test_validate_dataset_rejects_unpaired_files(tmp_path):
    _complete_dataset(tmp_path)
    (tmp_path / "masks" / "train" / "orphan.png").write_bytes(b"not-an-image")
    with pytest.raises(ValueError, match="Unpaired"):
        validate_dataset(tmp_path)
