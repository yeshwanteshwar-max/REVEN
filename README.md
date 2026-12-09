# RAVEN v2

**Road Awareness, Vision Estimation & Navigation** is an experimental perception and autonomy-software prototype for the JEV–RAVEN ground vehicle. This repository currently contains a camera-based semantic-perception prototype, passive hardware inventory and mock interfaces, software safety checks, learning-governance utilities, and an offline supervised vision-training workflow.

> **Status and safety:** RAVEN v2 is not a complete or certified autonomous-driving system. The ROS 2/Jazzy adapter is not validated, physical vehicle drivers and actuator protocols are not implemented, and no real motor commands are generated. Do not use model confidence or this software alone to authorize vehicle motion. Keep physical actuation disabled until the vehicle's hardware safety path, sensors, geometry, calibrations, and commissioning tests are independently verified.

## Download the v2 source

[Download the current RAVEN v2 source ZIP](https://github.com/yeshwanteshwar-max/REVEN/archive/refs/heads/arena/00c1ba21-reven.zip). It contains the tracked project files and documentation, without Git history, local virtual environments, or generated model artifacts.

## What is implemented

| Area | Current implementation | Important limitation |
|---|---|---|
| Camera perception | Four concurrent OpenCV readers; shared SegFormer inference in configurable batches; 2×2 dashboard; host-receive timestamp/skew monitoring | Source-preserving semantic bundle only. No hardware clock synchronization, calibrated spatial fusion, metric depth, instance tracking, or vehicle-frame obstacles. |
| Vision ML | Dataset checks, sequence-disjoint split validation, SegFormer fine-tuning, pixel metrics, dataset fingerprint, versioned candidate artifacts | No labeled RAVEN dataset is included; model training and task accuracy are not established. |
| Hardware discovery | Passive OS camera/serial inventory; explicit unconfigured health states; fixture-only mock sensor readings | Does not identify a sensor just because a device path exists; does not probe unknown buses or open unknown serial devices. |
| Safety software | Fail-closed high-level command checks for configured limits, freshness, obstacle clearance, localization, confidence and geofence | Not a hardware E-stop, safety-rated controller, contactor interface, or independent motor-disable path. |
| Learning governance | Experience logging, diagnostic event handling, reward calculation, candidate evaluation and explicit policy promotion/rollback helpers | Not the JEV decision engine, not a trained RL driving policy, and not connected to a robot controller. |
| ROS 2 | A perception adapter skeleton under `ros2_ws/` | Jazzy build/run is unverified. The requested 4WS vehicle stack, Nav2, TF, sensor drivers, and simulation are not complete. |

## System overview

```mermaid
flowchart LR
  CAM1[Front-center camera] --> CAP[Four independent capture threads]
  CAM2[Front-left camera] --> CAP
  CAM3[Front-right camera] --> CAP
  CAM4[Rear camera] --> CAP
  CAP --> TS[Host receive timestamps and skew check]
  TS --> BATCH[Shared SegFormer batch inference]
  BATCH --> VIEWS[Per-camera semantic predictions]
  VIEWS --> BUNDLE[Source-preserving observation bundle]
  BUNDLE --> VIEW[2x2 live dashboard / optional recording]
  CAL[Validated camera calibration] -. required before spatial fusion .-> SPATIAL[Not implemented / disabled]
  DATA[Human-labeled masks] --> CHECK[Dataset and split validator]
  CHECK --> TRAIN[Offline SegFormer fine-tuning]
  TRAIN --> EVAL[Validation and held-out test metrics]
  EVAL --> CAND[Versioned candidate artifact]
  CAND -. explicit local review only .-> BATCH
  SAFE[Fail-closed software checks] -. not a hardware safety path .-> CMD[High-level command proposal]
```

The diagram shows the implemented prototype and the offline model-training path. The candidate model is not an autonomous decision policy and the current ROS adapter does not wire this graph into a physical vehicle.

## Requirements and installation

The perception and training code is Python-based. The project was developed with Python 3.12; `pyproject.toml` declares Python 3.10 or newer. Install into an isolated environment.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Ubuntu / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The requirements select CPU PyTorch by default. For CUDA, install the PyTorch build that matches the machine's supported CUDA setup using the official PyTorch selector, then install the remaining requirements. `--device cuda` fails clearly if CUDA is unavailable. SegFormer checkpoint files are fetched/cached through Hugging Face; set `HF_HOME` to change the cache location. A network connection or a populated local cache is required for the first model load.

## Run the perception prototype

```bash
python main.py --source 0
python main.py --source input/videos/campus_road.mp4 --save
python main.py --source 0 --device cpu --width 1280 --height 720
python main.py --source 0 --no-display --max-frames 20
```

`--source` accepts a camera index or video path. Other options include `--device auto|cpu|cuda`, `--model-id`, `--width`, `--height`, `--save`, `--no-display`, `--max-frames`, and `--confidence` (per-pixel class probability threshold). A custom local checkpoint can be selected with `--model-id models/candidates/<version>` for offline perception review only; baseline weights remain the default. This option does not enable autonomy or actuators.

Dashboard controls: **Q/ESC** quit, **P** pause/resume, **S** save a screenshot, **M** toggle semantic overlay, **B** toggle road corridor lines. With `--save`, annotated video and a road-mask video are saved under `output/`; logs and a session summary are written under `output/logs/`.

## Test four cameras at once

The multi-camera viewer uses four separate OpenCV sources, one capture thread per source, and one shared SegFormer model that can batch the latest frames. First check available OpenCV camera indices (this explicitly opens each requested index briefly):

```bash
python scripts/probe_camera_indices.py --max-index 8
# On Windows, if needed:
python scripts/probe_camera_indices.py --max-index 8 --backend dshow
```

Set four distinct device IDs in `config/cameras.yaml` (the sample `0,1,2,3` values are examples and may not match the host), then run:

```bash
python scripts/multi_camera_viewer.py --config config/cameras.yaml --device auto
```

Press **Q/ESC** to quit and **S** to save a dashboard screenshot. Add `--save` to write `output/annotated/four_camera_test.mp4`. Reduce memory use with `--inference-batch-size 1`; default is 4. Detailed Iriun Webcam/USB setup, sync interpretation and troubleshooting are in [`docs/multi_camera_testing.md`](docs/multi_camera_testing.md).

Iriun Webcam is usable only if its desktop receiver exposes a camera source to OpenCV. One Iriun feed is one view, not four; use four distinct feeds/devices, such as one Iriun source and three USB cameras. The application bundles predictions by source and checks **host arrival-time skew**. It does not claim hardware synchronization or spatial fusion: calibration is absent and cross-camera object coordinates are not produced.

## Perception package map

| File | Responsibility | Inputs / outputs |
|---|---|---|
| `raven/capture.py` | Open/release OpenCV video or camera capture | Video/camera source → BGR frames |
| `raven/multi_camera.py` | Four concurrent readers, latest-frame retention, host timestamp/skew checks, source-preserving observation bundle | Four distinct sources → per-camera timestamped frames and bundle metadata |
| `raven/preprocessing.py` | Frame checks, optional supplied-calibration undistortion, resizing, color conversion | BGR frame → preprocessed RGB image |
| `raven/segmentation.py` | Lazy SegFormer model loading and single/batched inference | RGB image(s) → semantic labels, confidence maps, class masks |
| `raven/geometry.py` | Road-mask cleanup, connected-component choice, pixel-space road edges/center | Road mask → pixel curves, width and heuristic confidence |
| `raven/object_extraction.py` | Connected semantic regions and bounding boxes | Class masks → image-space regions; not instance detection/tracking |
| `raven/pipeline.py` | Compose segmentation, geometry, object regions and timing | One frame → structured result dictionary |
| `raven/visualization.py` | Render overlay and 2x2 dashboard | Frame/result → annotated images |
| `raven/metrics.py` | Binary mask metrics against supplied labels | Prediction and ground truth → IoU, precision, recall, pixel accuracy |
| `main.py` | Single-camera CLI loop, capture lifecycle, display, optional video saving | CLI parameters → perception session |
| `scripts/multi_camera_viewer.py` | Four-camera test UI, batched model calls, source health and optional dashboard recording | `config/cameras.yaml` → live four-view perception test |
| `scripts/probe_camera_indices.py` | Explicit short camera-open/read probe | Candidate OpenCV indices → working/not-working read report |

Road edges and object boxes are in image pixels. The geometry confidence is heuristic, not a calibrated probability. Monocular RGB does not directly provide metric depth. The multi-camera viewer combines timestamped semantic outputs into one source-preserving observation bundle only; it does not fuse pixels/objects into vehicle-frame coordinates.

## Offline RAVEN vision training

The Colab notebook is [`notebooks/RAVEN_JEV_Offline_Vision_Training.ipynb`](notebooks/RAVEN_JEV_Offline_Vision_Training.ipynb). It calls the same reusable code as local training:

- `raven_learning/vision_training.py` — dataset validation, sequence-leakage checks, training, metrics, fingerprinting, and candidate artifact creation.
- `scripts/train_raven_vision.py` — local command-line entry point.
- `tests/test_vision_training.py` — synthetic tests for the image/mask contract.

### Dataset layout and label IDs

No dataset is bundled. Prepare RGB images and one-channel PNG masks with matching file stems:

```text
raven_dataset/
  images/{train,val,test}/<sequence>__<camera>__<frame>.jpg
  masks/{train,val,test}/<sequence>__<camera>__<frame>.png
```

The filename prefix before `__` identifies a recording sequence. Keep a complete sequence in only one split; the validator rejects sequence IDs shared across train/validation/test.

| Mask ID | Label |
|---:|---|
| 0 | background |
| 1 | drivable_surface |
| 2 | road_boundary |
| 3 | static_obstacle |
| 4 | dynamic_obstacle |
| 5 | person |
| 6 | vehicle |
| 255 | ignore / unlabeled |

Use consistent human annotation rules. Masks must be single-channel class-index images and match the source image dimensions. Ambiguous or occluded pixels may be marked `255`. These semantic labels are not range/depth values.

### Validate and train locally

```bash
python scripts/train_raven_vision.py \
  --dataset /path/to/raven_dataset \
  --validate-only

python scripts/train_raven_vision.py \
  --dataset /path/to/raven_dataset \
  --output models \
  --epochs 5 \
  --batch-size 4 \
  --image-size 512 \
  --device auto \
  --seed 42
```

The trainer fine-tunes the SegFormer-B0 Cityscapes checkpoint, selects the best epoch by validation mean IoU excluding background, and then evaluates the held-out test split. It saves model/processor files, training history, test metrics, class metadata, and a dataset fingerprint under `models/candidates/<version>/`. `models/` is ignored by Git.

Metrics are semantic pixel metrics only. They do not establish range accuracy, obstacle clearance, calibrated confidence, or safe motion. Review per-camera and per-condition performance, especially false negatives and rare hazards. Training is not reported as complete unless it has actually been run on reviewed labeled data.

### Candidate review and safety boundary

Candidate models are never automatically promoted or loaded as the active default. A manually selected checkpoint is for offline perception review; separate validation, approval and rollback are required for any release. Hard safety constraints must remain outside learned model confidence. This workflow does not train or deploy an RL policy, issue steering/throttle, or arm the vehicle.

## Hardware inventory and mock interfaces

Hardware values default to unknown in `config/hardware_profile.yaml`. Inventory reads operating-system device listings and serial-port names passively; it does not probe unknown I2C/SPI devices or open unidentified serial ports. Unconfigured sensors report `UNCONFIGURED`. Mock interfaces return only explicitly supplied fixture samples and label their source as mock.

```bash
python -m raven_hardware --profile config/hardware_profile.yaml
python -m raven_hardware --output output/logs/hardware_inventory.json
```

Device enumeration does not prove a camera stream works or identify a device as a specific sensor. The repository does not provide confirmed physical IMU, wheel encoder, steering feedback, ultrasonic, motor-controller, or E-stop integration for the JEV–RAVEN vehicle.

## Safety and learning governance

`raven_safety/` applies software checks to high-level command proposals. Its default configuration in `config/safety.yaml` intentionally fails closed while limits are unknown. It is not an independent hardware safety controller, E-stop circuit, watchdog, contactor controller, or motor-disable feedback path. The Raspberry Pi/ROS computer must never be the sole safety layer for the physical vehicle.

`raven_learning/` contains diagnostic-event, reward, experience-store, correction-workflow, and versioned-policy lifecycle helpers. These helpers are not integrated into a complete JEV state/decision engine, do not update active weights during operation, and cannot override hard safety constraints.

## ROS 2 status

`ros2_ws/src/raven_perception` is a ROS perception adapter skeleton. The repository's target is ROS 2 Jazzy on Ubuntu 24.04, but Jazzy build/run has not been verified in this environment. Do not treat the ROS package as a complete vehicle bringup.

The requested 4WS kinematics and actuators, wheel/steering feedback, IMU and encoder drivers, ultrasonic STM32 bridge, sensor fusion, Nav2 costmaps, collision monitor integration, Gazebo simulation, and full JEV decision engine are not implemented as a validated end-to-end system here. No ROS/Nav2/HAL plugin or physical motor protocol is claimed compatible or tested by this prototype.

## Tests

Run the suite from the repository root:

```bash
python -m pytest -q
```

Tests cover software plumbing, synthetic geometry/frames, safety checks, passive hardware inventory, learning-governance helpers, synthetic segmentation datasets, and four concurrent readers using generated video files. They do not measure model accuracy, validate physical USB/Iriun camera behavior, validate ROS 2/Jazzy, emulate the physical 4WS vehicle, or certify safety. The latest local suite completed with **32 passed**. Actual model training remains unverified because no labeled RAVEN dataset was available.

## Repository map

```text
config/                    Runtime, safety, hardware, training, and four-camera configuration
raven/                     Camera perception, concurrent capture and pixel-space geometry package
raven_hardware/            Passive inventory, health states, and mock interfaces
raven_learning/            Experience/governance helpers and offline vision trainer
raven_safety/              Fail-closed software command supervisor
ros2_ws/src/raven_perception/  Unvalidated ROS perception adapter skeleton
notebooks/                 Google Colab vision-training notebook
scripts/                   Local training entry point
input/                     Sample image/video inputs
output/                    Generated outputs (ignored except placeholders)
datasets/                  User-provided datasets (not bundled)
docs/                      Architecture, audit, ML pipeline, and camera-test documentation
tests/                     Automated tests
```

For the detailed training design and implementation status, see [`docs/jev_ml_pipeline.md`](docs/jev_ml_pipeline.md) and [`docs/ML_PIPELINE_UPDATE.md`](docs/ML_PIPELINE_UPDATE.md).
