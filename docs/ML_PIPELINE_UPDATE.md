# ML pipeline implementation update — 2026-12-08

## Existing project analysis

The repository is a Python computer-vision prototype, not yet a complete autonomous vehicle stack. Its existing path is OpenCV capture → SegFormer-B0 Cityscapes inference → pixel-space road corridor estimation and connected semantic regions → visualization. It includes passive hardware inventory, placeholder hardware interfaces, deterministic safety gating, experience storage, and versioned policy governance. The existing learning package does not train the vision model, and there is no labeled dataset in `datasets/`. The ROS package is an unvalidated Jazzy migration target. No JEV navigation/RL policy, ROS Nav2 stack, or real hardware control is present.

## Added/updated files

- `notebooks/RAVEN_JEV_Offline_Vision_Training.ipynb`: Colab workflow, dataset specification, dependency setup, Drive path configuration, validation, train/evaluate, qualitative visualization, and release safety boundaries.
- `raven_learning/vision_training.py`: reusable dataset validator, sequence leakage check, mask ID rules, dataset hash, SegFormer fine-tune loop, validation checkpoint selection, held-out test metrics, and candidate-only versioned output.
- `scripts/train_raven_vision.py`: local validation/training CLI.
- `tests/test_vision_training.py`: synthetic tests for valid dataset contract, cross-split sequence leakage, unknown class IDs, and unpaired files.
- `raven/multi_camera.py`, `config/cameras.yaml`, and `scripts/multi_camera_viewer.py`: four independent OpenCV capture threads, latest-frame handling, host receive-time skew monitoring, shared batched SegFormer inference, and a 2x2 per-view dashboard. The bundle deliberately has `spatial_fusion_enabled: false` until calibration and synchronization are validated.
- `scripts/probe_camera_indices.py`: explicit short camera-open/read probe for local OpenCV device indices.
- `docs/multi_camera_testing.md` and `docs/DEPENDENCY_GRAPH.md`: live camera setup, Iriun/USB limitations, architecture flow, and troubleshooting.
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

A local `.venv` with pytest, NumPy, Pillow, PyYAML, and headless OpenCV ran the suite with **32 passed**, including generated four-video concurrent capture, source/config/bundle checks, and verification that each capture thread releases its own OpenCV handle. A four-video end-to-end smoke test with a deterministic fake batch segmenter produced four per-camera pipeline outputs and a complete, fresh bundle; spatial fusion remained disabled. `compileall`, both multi-camera/probe CLI help paths, and `git diff --check` also passed. No physical Iriun/USB cameras were available here, and PyTorch/Transformers plus labeled RAVEN training data were not present; physical camera operation, batched inference with real SegFormer weights, training metrics, and hardware camera synchronization are therefore not verified or claimed. The next hardware test must use distinct sources, inspect per-view freshness/skew, calibrate every camera, and keep spatial fusion disabled until validated geometry exists.
