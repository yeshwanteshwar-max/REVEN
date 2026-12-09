# RAVEN / JEV ML pipeline design (vision candidate workflow)

## Scope and intentional boundary

This implementation adds **offline supervised semantic segmentation** to RAVEN and a four-source local camera test harness. It fine-tunes SegFormer-B0 for a task-specific pixel taxonomy and checks host-side frame arrival skew. It does not provide hardware camera-clock synchronization, calibrated multi-view geometry, metric depth, the larger JEV decision engine, PPO/RL, or a navigation policy. It cannot command actuators. Semantic class confidence must not grant permission to move; the independent safety supervisor remains authoritative.

## Data flow

```mermaid
flowchart LR
  A[Four camera recordings] --> B[Human-reviewed pixel masks]
  B --> C[Sequence-disjoint train / val / test]
  C --> D[Dataset validator + fingerprint]
  D --> E[SegFormer-B0 fine-tune]
  E --> F[Validation mIoU checkpoint selection]
  F --> G[Held-out test metrics + qualitative review]
  G --> H[Versioned candidate artifact]
  H -. explicit independent review only .-> I[Optional local perception experiment]
  I --> J[Hard safety supervisor remains separate]
```

`raven_learning/vision_training.py` owns data-contract validation, fine-tuning, metrics, candidate metadata, and fingerprinting. `scripts/train_raven_vision.py` is the local entry point. `notebooks/RAVEN_JEV_Offline_Vision_Training.ipynb` mounts a user-managed Drive dataset and calls the same code, rather than maintaining a separate trainer implementation. `raven/segmentation.py` maps the candidate's known class names into the existing frame pipeline masks.

## Inputs and annotation contract

Images are RGB and paired by stem with a one-channel PNG mask. The dataset layout is documented in README. Each filename begins with a recording/drive sequence ID before `__`; the validator rejects a sequence found across multiple splits. This is a leakage guard, not a substitute for auditing camera session overlap. Masks use the fixed IDs in `CLASS_NAMES`: background, drivable surface, road boundary, static obstacle, dynamic obstacle, person, vehicle; 255 is ignored. Label-policy consistency and human review are critical; this code cannot repair inaccurate annotations.

The data fingerprint hashes ordered split/sample IDs and the complete mask-file bytes. Metadata records data counts and fingerprint, model initialization, training parameters, best validation score, test metrics, and the explicit candidate-only status. Do not put private personal data or secrets into a dataset or its metadata.

## Training and evaluation

The trainer initializes a pretrained SegFormer-B0 backbone and replaces/reinitializes the semantic classifier for seven labels. Images are bilinearly resized, labels nearest-neighbor resized, and `255` pixels ignored by cross entropy. The best checkpoint is selected using validation mean IoU over non-background classes. The held-out test split is evaluated after selection. It also reports per-class IoU, pixel accuracy, and a confusion matrix.

These are semantic pixel metrics. They do not represent meters, object range, collision probability, calibrated confidence, or safe motion. For camera-specific analysis, partition evaluation externally by `camera` token and report performance under expected terrain, day/night, weather, glare, motion blur, occlusion, and rare hazards. Review false negatives and boundary quality. Dataset distribution and annotation quality determine generalization.

## Artifacts and release control

Outputs go under `models/candidates/<UTC-version>/`; this directory is git-ignored. It contains model/processor files, `training_history.json`, and `raven_candidate_metadata.json`. The trainer never writes to an active model path, never alters JEV/policy-manager state, and never promotes a checkpoint. `main.py --model-id <candidate-dir>` is a manual local perception selection switch only; it does not enable autonomy or control. Baseline remains the default.

Before any candidate is used outside offline analysis, perform an independent review: compare to the baseline, test all camera views and degradation modes, verify class IDs and model preprocessing, measure latency/memory, run camera dropout and timestamp faults, inspect outputs alongside calibrated sensor evidence, perform software-in-loop tests, and retain a rollback artifact. For any physical vehicle, require the project's independent E-stop/motor-disable path, validated geometry and sensors, and explicit safety commissioning; this ML pipeline is not an arming mechanism.

## Known limitations

- No labeled RAVEN data is currently checked into this repository; actual training/accuracy is therefore unverified.
- Training/evaluation require PyTorch, Transformers, NumPy and Pillow. They were not present in the coding environment during this change.
- The four-camera harness provides a source-preserving semantic observation bundle and approximate host receive skew only. It does not provide instance tracking, 3-D localization, calibrated range, geometric cross-camera fusion, or ROS 2 message output.
- GPU memory and runtime vary. Begin with a small, representative experiment; record environment/package versions in experiment management before comparing candidate scores.
- This is not the complete JEV decision model and not a substitute for controls engineering or safety validation.
