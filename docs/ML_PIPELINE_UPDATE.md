# ML pipeline implementation update — 2026-12-08

## Existing project analysis

The repository is a Python computer-vision prototype, not yet a complete autonomous vehicle stack. Its existing path is OpenCV capture → SegFormer-B0 Cityscapes inference → pixel-space road corridor estimation and connected semantic regions → visualization. It includes passive hardware inventory, placeholder hardware interfaces, deterministic safety gating, experience storage, and versioned policy governance. The existing learning package does not train the vision model, and there is no labeled dataset in `datasets/`. The ROS package is an unvalidated Jazzy migration target. No JEV navigation/RL policy, ROS Nav2 stack, or real hardware control is present.

## Added/updated files

- `notebooks/RAVEN_JEV_Offline_Vision_Training.ipynb`: Colab workflow, dataset specification, dependency setup, Drive path configuration, validation, train/evaluate, qualitative visualization, and release safety boundaries.
- `raven_learning/vision_training.py`: reusable dataset validator, sequence leakage check, mask ID rules, dataset hash, SegFormer fine-tune loop, validation checkpoint selection, held-out test metrics, and candidate-only versioned output.
- `scripts/train_raven_vision.py`: local validation/training CLI.
- `tests/test_vision_training.py`: synthetic tests for valid dataset contract, cross-split sequence leakage, unknown class IDs, and unpaired files.
- `raven/`: contains the existing perception modules as an importable package. The prior flat layout could not satisfy `from raven.*` imports or test collection from a fresh checkout; moving the modules into this package fixes that source-layout defect without duplicating implementations.
- `raven/segmentation.py`: normalize RAVEN training labels into the existing road/boundary/obstacle/object semantic mask interface.
- `object_extraction.py`: road-boundary semantic masks are not interpreted as object obstacles.
- `main.py`: `--model-id` allows a deliberately selected local candidate for offline perception review; baseline remains default.
- `config/raven.yaml`, `README.md`, `docs/jev_ml_pipeline.md`: class taxonomy, commands, design and limitations.

## Model contract

The model is supervised SegFormer semantic segmentation with labels `background`, `drivable_surface`, `road_boundary`, `static_obstacle`, `dynamic_obstacle`, `person`, `vehicle`, plus ignored mask ID 255. Inputs must have paired RGB images and one-channel class-ID PNG masks. Train/validation/test are separated by recording sequence. Selection is by validation mean IoU excluding background, and test metrics are computed on the held-out test set. Output is stored under the ignored `models/candidates/` path, not activated or promoted.

## Safety and scope

This is not reinforcement learning, a complete JEV decision engine, a depth model, or a navigation/controller policy. Semantic segmentation scores are pixel metrics only. They are not metric range or permission to move. No active checkpoint is automatically updated, and model confidence cannot override the hard safety gate. No new ROS, motor, or actuator interfaces were added.

## Validation status for this change

A local `.venv` was created with pytest, NumPy, Pillow, and headless OpenCV. `python -m pytest -q` completed with **27 passed**. `compileall`, both CLI `--help` paths, JSON parsing and Python-cell syntax checks for the notebook, a synthetic dataset `--validate-only` run, and `git diff --check` completed successfully. PyTorch and Transformers were not installed, and the repository contains no labeled RAVEN dataset; model fine-tuning, actual checkpoint inference, and model accuracy are therefore **not run or claimed**. Next verification: execute a small Colab/GPU or local training smoke test on reviewed labeled data, inspect the held-out metrics and artifact metadata, then complete independent safety/performance review before considering any separate release.
