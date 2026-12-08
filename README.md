# RAVEN — Road Awareness, Vision Estimation & Navigation

## Version 2 source archive

Download the current Version 2 source snapshot as a ZIP from the active development branch: [Download RAVEN v2](https://github.com/yeshwanteshwar-max/REVEN/archive/refs/heads/arena/00c1ba21-reven.zip). This archive contains the tracked project source and documentation; it does not include Git history, local environments, or generated model artifacts.

RAVEN v1 is a perception prototype for recorded road video and live cameras. It uses NVIDIA SegFormer-B0 Cityscapes for semantic segmentation, then estimates a road corridor from the model's **road** class. The corridor edges are physical semantic road boundaries, not painted lane markings. Pixel widths are not metric measurements. This is not a certified autonomous-driving system and sends no vehicle controls.

## Environment and installation

Developed for Windows 10/11 with Python 3.12. Create the local environment and install dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The requirements select CPU PyTorch by default. For a CUDA machine, replace the torch line with the command from the current PyTorch installation selector that matches the installed CUDA driver/runtime, then install the remaining requirements. RAVEN checks `torch.cuda.is_available()` and errors clearly if `--device cuda` is requested but unavailable. Model files are cached using the Hugging Face cache; set `HF_HOME` to choose its location. The model is loaded once per application run.

## Run

```powershell
.\.venv\Scripts\python.exe main.py --source 0
.\.venv\Scripts\python.exe main.py --source "input/videos/campus_road.mp4" --save
.\.venv\Scripts\python.exe main.py --source 0 --device cpu --width 1280 --height 720
.\.venv\Scripts\python.exe main.py --source 0 --no-display --max-frames 20
```

`--source` accepts a camera index or video path. Other options are `--device auto|cpu|cuda`, `--width`, `--height`, `--save`, `--no-display`, `--max-frames`, and `--confidence` (per-pixel class probability cutoff). Dashboard controls: Q/ESC quit, P pause/resume, S save screenshot, M toggle semantic overlay, B toggle corridor lines. `--save` writes `output/annotated/raven_output.mp4` and `output/masks/road_mask.mp4`. Logs and session summary go to `output/logs/raven_session.log` and stdout.

## Design

- `raven/capture.py` owns/release OpenCV capture resources; `raven/preprocessing.py` validates, optionally undistorts, resizes, and converts BGR to RGB.
- `raven/segmentation.py` runs SegFormer under `torch.inference_mode()`, upsamples class probabilities to input dimensions, and builds masks using the loaded model's `id2label` map.
- `raven/geometry.py` closes small gaps, selects a substantial component reaching the lower image, samples horizontal scanlines, fits robust-enough quadratic edge curves, and reports pixel width, approximate curvature coefficient, and a heuristic confidence. The confidence is not a calibrated probability. Missing/implausible results are marked uncertain.
- `raven/object_extraction.py` provides connected semantic regions and boxes. It does not detect instances independently or track them; adjacent same-class objects may merge.
- `raven/visualization.py` renders actual masks and regions and composes a 2x2 dashboard. `raven/metrics.py` computes mask IoU, pixel accuracy, precision, and recall against supplied ground truth.
- `raven/pipeline.py` exposes the frame-level result dictionary. `ros2_ws/` contains an independent ROS perception adapter skeleton. Its current source was developed against Humble and remains unvalidated for the requested Jazzy target.

## Hardware inventory (Stage 1)

The host/sensor inventory is passive: it reads OS device listings and serial port names, but never opens an unknown serial port or probes I2C. Hardware values default to unknown in `config/hardware_profile.yaml`. Unconfigured sensors report `UNCONFIGURED`; fixture drivers return only explicitly supplied samples and label them `mock_fixture`.

```powershell
.\.venv\Scripts\python.exe -m raven_hardware --profile config/hardware_profile.yaml
.\.venv\Scripts\python.exe -m raven_hardware --output output/logs/hardware_inventory.json
```

The report includes OS/CPU/RAM/GPU/CUDA/Python/ROS/disk, passive camera and serial enumeration, and profile health for IMU, encoders, and the eight named ultrasonic positions. Camera enumeration is not equivalent to a successfully opened image stream.

## Safety and learning governance (simulation/software only)

- `raven_safety/` rejects commands if robot-specific limits, critical sensor freshness, localization uncertainty, obstacle clearance, road confidence, or a geofence are missing or violated. The default [safety profile](config/safety.yaml) intentionally fails closed. This emits high-level accepted/zero commands only; it does not connect to a motor controller.
- `raven_learning/` contains deterministic error-event handling, a configurable reward function, SQLite experience logging, candidate policy evaluation/promotion/rollback, and a correction workflow. Cross-sensor error claims require independent evidence. Candidate evaluation cannot deploy a policy; promotion requires an explicit approval flag.
- `raven_learning/vision_training.py` and `scripts/train_raven_vision.py` provide a supervised RAVEN semantic-segmentation training path: strict image/mask validation, sequence-disjoint splits, SegFormer fine-tuning, validation/test pixel metrics, dataset fingerprinting, and versioned candidate-only artifacts. `notebooks/RAVEN_JEV_Offline_Vision_Training.ipynb` is the Google Colab guide/runner for this pipeline.
- This is **vision training, not an RL navigation policy**. It neither infers metric depth nor issues vehicle commands. Gymnasium/Gazebo wiring, PPO training, Nav2 integration, and a real dashboard for learning metrics are not implemented or validated. No training or deployment result is claimed.

## RAVEN / JEV supervised vision training (offline only)

The Colab notebook is `notebooks/RAVEN_JEV_Offline_Vision_Training.ipynb`. It fine-tunes the existing SegFormer-B0 baseline for visible drivable surface, road boundary, static/dynamic obstacles, people and vehicles. Colab's default GPU is optional; CPU is supported but training may be slow. No dataset is included in this repository, so training is intentionally not run by default.

Dataset layout and mask contract:

```text
raven_dataset/
  images/{train,val,test}/<sequence>__<camera>__<frame>.jpg
  masks/{train,val,test}/<sequence>__<camera>__<frame>.png
```

Masks must be single-channel PNG class IDs: `0 background`, `1 drivable_surface`, `2 road_boundary`, `3 static_obstacle`, `4 dynamic_obstacle`, `5 person`, `6 vehicle`; `255` means ignore/unlabeled. Keep complete recordings/sequences in one split to avoid near-duplicate video-frame leakage. Label RGB images with a consistent policy; never encode estimated depth as a class/range target. See the notebook for annotation guidance.

Local validation and training:

```bash
python scripts/train_raven_vision.py --dataset /path/to/raven_dataset --validate-only
python scripts/train_raven_vision.py --dataset /path/to/raven_dataset --output models --epochs 5 --batch-size 4 --device auto
```

The trainer chooses the best epoch by validation mean IoU (excluding background), evaluates the held-out test split, and writes model weights, class metadata, training history, and metrics under `models/candidates/<version>/`. `models/` is git-ignored. A candidate is **never active by default**. To manually run the existing viewer against a reviewed local checkpoint, specify `--model-id models/candidates/<version>`; this only changes the local perception checkpoint and does not authorize movement. Custom class names are normalized into the existing road/object mask interface by `raven/segmentation.py`.

Metrics are pixel-level semantic segmentation metrics, not range accuracy, obstacle clearance, calibrated confidence, or autonomous-driving safety. Evaluate per camera, lighting/weather, rare events and failure cases, review false negatives, and compare against the baseline before any separately governed release. There is no automatic model promotion or active-weight mutation. Hard safety controls remain independent of perception and JEV confidence.

## Tests

Run `.\.venv\Scripts\python.exe -m pytest -q`. Tests use a generated tiny video, synthetic road masks, a deterministic fake segmenter, and synthetic class-index datasets. They validate code plumbing and data-contract enforcement only; they do not measure SegFormer accuracy. For real accuracy, compare predictions with manually labeled masks using `raven.metrics.evaluate_mask` or the training evaluator.

## ROS 2 Jazzy (Ubuntu 24.04 / WSL2)

The v2 target is ROS 2 Jazzy on Ubuntu 24.04 in WSL2, not the Windows `.venv`. An Ubuntu 24.04.5 WSL distro is now installed, alongside the pre-existing Ubuntu 26.04 distro, but Jazzy itself is not installed. The ROS apt metadata bootstrap download was blocked by GitHub connection resets, so the current ROS adapter remains unbuilt/unrun and must not be treated as Jazzy-validated.

```bash
sudo apt update
sudo apt install ros-jazzy-desktop ros-jazzy-cv-bridge python3-colcon-common-extensions python3-pip
source /opt/ros/jazzy/setup.bash
python3 -m pip install -r /mnt/c/path/to/RAVEN/requirements.txt
python3 -m pip install -e /mnt/c/path/to/RAVEN
cd /mnt/c/path/to/RAVEN/ros2_ws
colcon build --symlink-install
source install/setup.bash
ros2 run raven_perception raven_perception_node
```

Replace `/mnt/c/path/to/RAVEN` with the workspace's actual WSL mount path. The node subscribes to `/camera/image_raw` and publishes `/raven/road_mask`, `/raven/annotated`, and JSON status on `/raven/perception_status`. Image headers are copied from input. No metric navigation coordinates or motor commands are published. The ROS 2 build and node require a configured Jazzy WSL2 environment and were not tested on this Windows host.

## Limitations

Cityscapes is trained for urban scenes; gated campuses, unmarked roads, occlusion, rain, and unusual camera mounting may reduce quality. Connected-region object boxes are not a substitute for an instance detector. The geometry confidence is heuristic, temporal smoothing is not yet applied, and live capture can be limited by driver buffering. No measured model accuracy is included without labeled ground truth. Model download requires network access or a populated Hugging Face cache.
