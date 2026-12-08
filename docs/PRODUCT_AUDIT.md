# RAVEN v2 Product Audit

Audit date: 2026-12-08. Scope: files present in the opened workspace, installed Windows `.venv`, executed v1/v2 tests, passive hardware inventory, and saved v1 outputs. Enumerated devices are not assumed to be configured sensors.

## Environment and validation evidence

- Host: Windows 11, Python 3.12.10, 4 physical / 8 logical CPU cores.
- Memory visible to the process: 7.86 GiB total; observed available RAM ranged from 0.81 to 1.06 GiB. C: had 139.01 GiB total / 18.06 GiB free at inventory time.
- Runtime libraries: PyTorch 2.15.0+cpu, CUDA unavailable, OpenCV 4.14.0, NumPy 2.5.5, SciPy 1.18.1, Transformers 5.27.0, pytest 8.4.2, pyserial 3.5. `pip check` reported no broken requirements.
- Windows PnP enumeration found an `Integrated Webcam`; this is device enumeration only. OpenCV camera index 0 failed to open/read under the default and DirectShow backends. PySerial enumerated COM3 (Intel AMT SOL) and Bluetooth COM4/COM5; none were opened or identified as a sensor.
- A prior v1 run loaded the requested SegFormer checkpoint from cache, processed two 12-frame video excerpts, and saved annotated and road-mask MP4s. The current suite includes v1 perception plus hardware-inventory, safety-gate, and learning-governance coverage. No ground-truth masks were provided, so no accuracy score is available.
- `ros2` and `colcon` are not installed/available. WSL contains the prior Ubuntu 26.04.1 distro and the newly added Ubuntu 24.04.5 distro. Jazzy installation was attempted, but the official `ros2-apt-source` GitHub release asset reset connections in both WSL and Windows, so ROS packages/nodes remain unverified.
- NVIDIA tooling (`nvidia-smi`) is unavailable and this PyTorch build is CPU-only. The presence or model of a non-CUDA GPU cannot be established from this runtime.

## Subsystem status

| Subsystem | State | Existing implementation and files | Dependencies / evidence | Missing for v2 |
|---|---|---|---|---|
| A. Hardware identification | **PARTIALLY IMPLEMENTED** | `raven_hardware/` provides host inventory, passive Windows PnP/Linux `/dev/video*` camera listing, serial enumeration, profile diagnostics, health states, eight ultrasonic slots, unconfigured interfaces, and explicit fixture-only mocks. `config/hardware_profile.yaml` defaults unknown. | `python -m raven_hardware --output output/logs/hardware_inventory.json` ran. PnP found an Integrated Webcam; serial enumeration found COM3/COM4/COM5. Five new inventory/mock tests pass. | Model-specific IMU/encoder/sonar drivers, resolution/FPS enumeration, device measurement validation and health from live readings. |
| B. Camera integration | **PARTIALLY IMPLEMENTED** | `raven/capture.py` handles one OpenCV camera index or video; `raven/preprocessing.py` resizes, converts BGR/RGB, and optionally undistorts supplied calibration. A ROS perception subscriber exists. Passive PnP found an Integrated Webcam. | Video processing works. Live capture failed on default and DirectShow backends; the enumerated camera is not an operational RAVEN stream. ROS unavailable. | ROS publishers/CameraInfo, camera profile selection, calibration lifecycle, synchronization, image transport, camera TF, accessible camera driver and hardware test. |
| C. Road / curb perception | **PARTIALLY IMPLEMENTED** | `raven/segmentation.py` uses SegFormer-B0 Cityscapes labels; `raven/geometry.py` extracts pixel-space road edges/center; `raven/object_extraction.py` extracts connected semantic regions; `raven/pipeline.py` joins them. | Real model inference and visual video outputs exist. No labeled curb/drivable-area dataset or evaluation. | Curbs are not a trained/dedicated output; no metric ground-plane geometry, lane-marking model, temporal filtering, road-loss fallback, confidence-calibrated uncertainty, or labeled-data evaluation. |
| D. IMU + encoder EKF | **MISSING** | No sensor interfaces, wheel odometry, `robot_localization` config, EKF, or TF publisher. | No IMU/encoder hardware was identified or tested. | Configured sensor conversion, timestamp/covariance validation, wheel odometry, EKF config and dropout/slip tests. |
| E. Visual SLAM | **MISSING** | No RTAB-Map integration, camera model, odometry, launch/config, database, or map persistence. | ROS and a calibrated RGB-D/stereo camera are unavailable. | Select a supported camera mode and transforms; integrate RTAB-Map and validate motion/loop closure. Monocular scale limits must remain explicit if that is the only camera. |
| F. 2D occupancy mapping | **MISSING** | No occupancy-grid producer, map management, or map TF. | No calibrated depth/SLAM/2D LiDAR output exists. | RTAB-Map or configured LiDAR source, map save/load/validation and map-to-odom ownership. |
| G. Camera + eight ultrasonic obstacles | **PARTIALLY IMPLEMENTED** | Camera-side semantic connected components in `raven/object_extraction.py`; model labels include Cityscapes object classes. No ultrasonic driver or ROS Range publisher. | V1 visual inspection showed some false positive person/car regions; no ultrasonic hardware. | Eight configured Range topics/frames, timeouts and invalid echo handling, range-layer integration, depth/range-grounded camera associations, and tracking. |
| H. Nav2 navigation | **MISSING** | No Nav2 launch, costmaps, planner/controller configuration, localization, collision monitor, or command path. `examples/path_planners.py` is a standalone reference and is not wired to ROS or a robot. | No ROS 2/Nav2 runtime or configured robot geometry. | Hardware-profile-derived Nav2, localization, costmaps, bounded command path, recovery and simulation validation. |
| I. Reinforcement learning | **PARTIALLY IMPLEMENTED** | `raven_learning/error_detector.py`, `reward.py`, `experience_store.py`, `policy_manager.py`, and `correction_engine.py` implement deterministic diagnostic events, reward scoring, SQLite experience records, explicit candidate evaluation/promotion/rollback, and a non-deploying correction workflow. | Unit tests cover independent-evidence requirements, reward penalties, SQLite persistence, candidate rejection/promotion/rollback, and no auto-deployment. No Gymnasium, SB3/PPO, Gazebo, training, or policy benchmark was run. | Gymnasium environment/ROS bridge, SB3/PPO, Gazebo/domain-randomized scenarios, evaluation reports/dashboard, experience replay and measured learning curves. |
| J. Safety monitoring | **PARTIALLY IMPLEMENTED** | `raven_safety/supervisor.py` validates bounded high-level commands against explicit profile limits, E-stop, sensor freshness, obstacle distance, road confidence, localization uncertainty, and geofence. Unknown profile fields fail closed. | Five unit tests cover pass/reject/slowdown paths. No Nav2, motor controller or physical E-stop is connected. | ROS command gate integration, acceleration/jerk and collision-monitor integration, hardware E-stop chain, vehicle-specific calibrated constraints, simulation/hardware safety validation. |

## Existing tests and outputs

- Tests present: `tests/test_capture.py`, `tests/test_geometry.py`, `tests/test_pipeline.py`, `tests/test_segmentation.py`, `tests/test_hardware_inventory.py`, `tests/test_safety_supervisor.py`, and `tests/test_learning_core.py`.
- Latest audit execution in `.venv`: **23 passed in 13.51s**; `pip check` is clean and `compileall` completed without errors. Coverage includes v1 perception, passive hardware inventory/mocks, safety gate behavior, error-event evidence, SQLite experience persistence, reward scoring, and policy governance. They do not validate ROS, hardware protocols, SLAM, EKF, Nav2, live sonar, physical safety, Gazebo, or PPO training.
- Existing verified v1 artifacts: `output/annotated/obstacle_segment.mp4`, `output/annotated/curve_segment.mp4`, matching `output/masks/*_mask.mp4`, and two dashboard screenshots in `output/snapshots/`.
- Existing ROS package: `ros2_ws/src/raven_perception`, a Humble-era adapter with one image subscriber and road/annotated/status publishers. Its package description now labels it a Jazzy migration target, but its source has not been migrated, built, or run under Jazzy. Ubuntu 24.04.5 WSL is available; ROS package installation was blocked before repository setup by the GitHub release asset connection reset.

## Current dependency graph proposal

The graph establishes data and safety dependencies before new packages are introduced. Simulation and physical hardware must feed the same typed interfaces; mock data must carry an explicit mock/simulation source label.

```mermaid
flowchart LR
  HP[Hardware profile] --> HD[Passive discovery and health]
  HP --> CAM[Camera driver and CameraInfo]
  HP --> IMU[IMU interface]
  HP --> ENC[Encoder interface]
  HP --> US[8 ultrasonic Range interfaces]
  CAM --> PER[SegFormer perception]
  CAM --> SLAM[RTAB-Map visual SLAM]
  IMU --> EKF[robot_localization EKF]
  ENC --> ODOM[Wheel odometry]
  ODOM --> EKF
  EKF --> TF[odom/base_link TF and filtered odometry]
  CAM --> SLAM
  TF --> SLAM
  SLAM --> MAP[Occupancy map and map/odom TF]
  PER --> OBS[Obstacle regions/tracks]
  US --> RANGE[Nav2 Range Sensor Layer]
  OBS --> COST[Nav2 costmaps, only with valid depth/range geometry]
  RANGE --> COST
  MAP --> NAV[Nav2 localization/planner/controller]
  COST --> NAV
  TF --> NAV
  NAV --> GATE[Independent safety supervisor]
  SAFE[Safety limits, E-stop, geofence] --> GATE
  GATE --> CTRL[Vehicle-specific controller interface]
  SIM[Gazebo worlds, sensors, and ground truth] --> GYM[Gymnasium ROS environment]
  NAV --> GYM
  GYM --> PPO[PPO training; simulation only]
  PPO --> CAND[Versioned candidate policy]
  CAND --> EVAL[Simulation regression and safety evaluation]
  EVAL --> APPROVE[Explicit promotion / rollback]
  APPROVE --> GATE
  HD --> DIAG[Diagnostics, experience store, dashboard]
  PER --> DIAG
  EKF --> DIAG
  SLAM --> DIAG
  COST --> DIAG
  NAV --> DIAG
  GATE --> DIAG
```

### Implementation order implied by dependencies

1. Hardware profile, passive inventory, typed interfaces and deterministic mocks.
2. ROS camera and calibration/TF contract; perception node migration from Humble to Jazzy.
3. Sensor drivers and validated wheel/IMU inputs; then `robot_localization` and TF ownership.
4. Camera-model/TF readiness; then RTAB-Map and occupancy-map output.
5. Ultrasonic Range topics and calibrated camera obstacle inputs; then costmap layers.
6. Hardware-profile-specific Nav2 and an independent safety command gate.
7. Gazebo-to-Gymnasium integration and offline PPO candidate evaluation, extending the tested reward/event/experience/policy lifecycle.

Nav2 and the RL policy must not bypass the safety gate. Camera pixels must not become metric costmap obstacles without depth or calibrated geometry. ROS package builds and all simulation/hardware claims remain **unverified** until run in a provisioned Ubuntu 24.04 / ROS 2 Jazzy environment.
