# EV Pod Autonomy Stack: Navigation, SLAM, Planning and ML Design

Oct 12, 2026 · @yeshwar

## Scope and assumptions

The recommendation is a LiDAR-inertial SLAM and map-based localization stack on ROS 2, with classical planning and control, and ML used only for perception. It is sized for one engineer building a geofenced, low-speed EV pod. Everything below rests on the assumptions in this table, so correct any that are wrong first.

| Item | Assumption | Why it matters |
| --- | --- | --- |
| Operating domain | Private campus, resort or industrial park; fixed mapped routes; at most 20 km/h | Lets you map once and localize against that map, instead of solving open-world driving |
| Passengers | 2 to 6 people on board | Makes this safety-critical, which shapes sensors, redundancy and testing |
| Vehicle | Ackermann steering with drive-by-wire access over CAN | Without steering, throttle and brake control from software, nothing here can run |
| Environment | Outdoors, partial GNSS loss under trees and buildings, rain and dusk | Rules out GNSS-only and camera-only localization |
| Compute | One Jetson AGX Orin-class module plus a separate safety microcontroller | Sets the model sizes and the latency budget |
| Team | You, plus a safety driver and a mechanic for testing | Drives the choice to reuse open-source components |

### What to confirm with the startup

- Does the pod already have a drive-by-wire interface, and who owns it?
- What are the top speed, passenger load and route length?
- Will it run on private land only? To my knowledge, India has no framework for driverless operation on public roads, so verify this before promising anything.
- What is the sensor and compute budget?
- Will there be a safety driver and an emergency stop during the pilot?

### On building it "entirely by yourself"

Owning the system does not mean rewriting every algorithm. Reuse proven open-source components (LIO-SAM, FAST-LIO2, Autoware.Universe modules, Lanelet2, GTSAM), and spend your own time on integration, tuning, evaluation and the safety layer. That is what a professional single-engineer build looks like. Also tell management early that a passenger-carrying vehicle needs a safety driver and an independent hardware stop, whatever the software does.

## Sensor suite and compute

Use one 3D LiDAR as the primary sensor, an IMU and RTK-GNSS for fusion, and cameras for perception only. LiDAR gives metric geometry that works day and night, which is why it anchors SLAM and localization here. Every sensor must be hardware time-synchronized (GNSS PPS plus PTP), because fusion quality is limited by timestamp error before it is limited by the algorithm.

| Sensor | Qty | Role | Rate | Candidates |
| --- | --- | --- | --- | --- |
| 3D LiDAR, 32 to 64 channels, 100 m range | 1 roof, plus 2 low corner units for blind spots | SLAM, map matching, obstacle detection | 10 Hz | Ouster OS1, Hesai Pandar, RoboSense |
| IMU, tactical or industrial grade | 1 | Motion prediction, LiDAR deskewing | 200 to 400 Hz | Xsens MTi, VectorNav, Bosch-class MEMS |
| RTK-GNSS with dual antenna | 1 | Global anchor, heading, map georeferencing | 10 Hz | u-blox ZED-F9P pair, Septentrio |
| Wheel encoders and steering angle | from the vehicle CAN bus | Odometry, kinematic model | 50 to 100 Hz | Existing vehicle sensors |
| Cameras, 1080p global or automotive HDR | 4 to 6 | Object classification, signs, lights, free space | 15 to 30 Hz | FLIR, Leopard Imaging, Arducam industrial |
| Radar or ultrasonic | 4 | Independent close-range braking backup | 20 Hz | Short-range automotive radar |
| Safety MCU with hardware e-stop | 1 | Watchdog, independent emergency stop | 100 Hz | STM32 or automotive-grade controller |

### Compute

- Main computer: Jetson AGX Orin 64 GB for perception inference, localization and planning on ROS 2.
- Safety MCU: separate board running no ML, only speed limits, heartbeat checks and the brake command.
- Power: isolated, filtered supply from the traction battery with a dedicated DC-DC converter for compute, so motor noise does not reset the computer.
- Storage: NVMe SSD for rosbag2 logging, since every test drive is future training and regression data.

Mount the LiDAR high and level, calibrate extrinsics (LiDAR to IMU to cameras to vehicle center) with a repeatable procedure, and version the calibration files in git. A bad calibration looks like an algorithm problem later.

## Localization and SLAM

Use SLAM once, to build the map, then localize against that fixed map every day after. A pod on fixed routes should not run SLAM live in production: map-based localization is more stable, cheaper to compute and easier to validate. The combination is LiDAR-inertial SLAM for mapping, NDT scan-to-map matching with an error-state Kalman filter for runtime localization, and a particle filter only for start-up and recovery.

| Layer | Algorithm | Role | Why this one |
| --- | --- | --- | --- |
| Mapping odometry | FAST-LIO2 (iterated Kalman filter on LiDAR plus IMU) | Accurate, fast motion estimate while surveying | Handles fast turns and sparse features, runs well on embedded CPUs |
| Mapping back-end | Pose-graph optimization in GTSAM with GNSS factors | Removes drift and aligns the map to the world | The same structure as LIO-SAM, which you can use directly as a starting point |
| Loop closure | Scan Context place recognition, then ICP or GICP verification | Closes loops on routes that return to the same place | Simple, robust descriptor for outdoor LiDAR |
| Runtime matching | NDT (normal distributions transform) scan-to-map, as in Autoware | 10 Hz pose correction against the prebuilt point cloud map | Smooth, tolerant of initial error, proven on road vehicles |
| Sensor fusion | Error-state Kalman filter (ESKF) | Fuses IMU, wheel odometry, steering, GNSS-RTK and NDT pose into one 50 Hz pose | Gives continuous output between LiDAR scans and a covariance you can monitor |
| Initialization and recovery | Monte Carlo localization (particle filter) | Finds the pod's pose at power-on or after a failure | Handles many possible starting poses and the kidnapped-robot case |

### Which particle filter, and where

Use Monte Carlo localization (MCL) with adaptive particle counts (KLD-sampling, roughly 500 to 5,000 particles), scored by NDT or likelihood-field match against the map. It runs only in two moments: at power-on, seeded by GNSS or a known depot pose, and when the health monitor declares localization lost. In steady state, the NDT plus ESKF tracker does the work, because particle filters at the full 3D resolution are expensive and jittery.

The lighter fallback is AMCL from Nav2 on a 2D occupancy grid cut from your map. It works for flat sites and is the fastest first milestone, but it struggles with ramps, rough ground and long featureless stretches. Do not use GMapping or FastSLAM, which are 2D indoor methods and are dated for this use.

### Localization health monitor

A localizer that does not know it is wrong is the real danger. Publish a health state every cycle from:

- NDT transform probability and the share of scan points that find a map match
- ESKF covariance and the innovation (the gap between predicted and measured pose)
- Disagreement between NDT pose and RTK-GNSS when GNSS is fixed
- Pose jumps larger than the vehicle could physically move

When health drops, the pod slows, then stops safely and reports a fault. Initial targets for your site, to be tuned with data: lateral error under 10 cm, heading error under 1 degree, and a lost-localization detection time under 0.5 s.

### Mapping workflow

1. Drive each route 2 to 3 times at 5 to 10 km/h with RTK-GNSS fixed, at different times of day.
2. Run FAST-LIO2 plus pose-graph optimization offline, add loop closures, and check them by hand.
3. Align the result to site coordinates using GNSS, then downsample to a 0.2 m voxel point cloud map for NDT.
4. Build a Lanelet2 vector map (lanes, speed limits, stops, crosswalks, station positions) on top of the point cloud.
5. Version both maps in git or DVC, and re-survey after construction or seasonal change. Each map is released only after replay tests pass.

Cameras can add visual-inertial odometry later (for example ORB-SLAM3) as a redundant check, but treat that as a stretch goal, not part of the first system.

## Perception and ML models

SLAM, localization, planning and control stay classical; ML is used only to see and understand the scene. Geometric and probabilistic methods can be tested, bounded and explained, which matters when people ride in the vehicle. ML earns its place where hand-written rules fail: recognizing pedestrians, vehicles, cyclists, signs and drivable surface.

| Task | Model | Input | Runs on | Priority |
| --- | --- | --- | --- | --- |
| 3D object detection | CenterPoint or PointPillars, trained with OpenPCDet or MMDetection3D | LiDAR point cloud | Orin GPU via TensorRT, FP16 | Must have |
| 2D object detection, signs and lights | YOLOv8 or YOLO11, medium size | Camera frames | Orin GPU or DLA via TensorRT, INT8 after calibration | Must have |
| Drivable area segmentation | Light segmentation network (SegFormer-B0, PIDNet or BiSeNet) | Camera frames | Orin GPU | Should have |
| Ground removal | Patchwork++ or RANSAC, not ML | LiDAR point cloud | CPU | Must have |
| Multi-object tracking | Kalman filter with Hungarian matching (AB3DMOT style), not ML | Detections from 3D and 2D | CPU | Must have |
| Sensor fusion of detections | Late fusion by overlap in 3D, later BEVFusion | LiDAR plus camera detections | Orin GPU | Should have |
| Trajectory prediction | Start with constant-velocity and lane-following rules; later a small learned model such as LaneGCN | Tracks plus Lanelet2 map | CPU, later GPU | Should have |
| Place recognition | Scan Context first; learned descriptors (MinkLoc3D, OverlapTransformer) only if it fails | LiDAR scans | CPU | Later |
| Weather and lens-dirt detection | Small image classifier | Camera frames | Orin GPU | Later |

### What not to build

Do not train an end-to-end driving network that maps pixels to steering. It needs enormous data, cannot be audited, and cannot be certified for passenger use. Do not rely on cameras alone for obstacle stops either; the LiDAR detector and the radar or ultrasonic backup must each be able to trigger a stop on their own.

### Obstacle logic that does not depend on ML

Alongside the detectors, run a class-agnostic check on the occupancy grid or clustered non-ground points inside the swept path of the vehicle. If anything solid sits there, the pod brakes, even when no model recognizes the object. This catches the cases ML misses (a fallen branch, an unusual cart), and it is the layer your safety argument will lean on.

## ML architecture structure

Structure the ML work as a data-to-deployment loop with six stages, and keep it separate from the real-time vehicle software. The vehicle only runs exported, frozen models; training, labeling and experiments live in their own repository and never touch the control path.

1. Data capture: log every drive with rosbag2 (MCAP format), with synchronized LiDAR, camera, IMU, GNSS and CAN.
2. Data engine: extract frames, remove personal data (faces, plates), and select hard cases such as night, rain, crowds and odd objects through uncertainty scoring and simple triggers.
3. Labeling: pre-train on public data (nuScenes, Waymo Open, KITTI), auto-label your own drives with the current model, then correct by hand in a labeling tool such as CVAT or Label Studio.
4. Training and tracking: PyTorch with OpenPCDet or MMDetection3D and Ultralytics, with experiments in MLflow or Weights & Biases, and data versions in DVC.
5. Validation gates: a model ships only if it beats the current one on a fixed held-out set from your own site and on a scenario list (pedestrian at dusk, child running, cart crossing). Metrics are mAP and NDS for 3D detection, mIoU for segmentation and HOTA for tracking.
6. Export and deploy: PyTorch to ONNX to TensorRT (FP16 first, INT8 only with calibration data and an accuracy check), loaded by a ROS 2 inference node in C++.

### Latency budget

From sensor timestamp to a tracked object list, aim for under 100 ms at 10 Hz. A workable split is about 30 ms for 3D detection, 15 ms for 2D detection (parallel, on the GPU or DLA), 10 ms for ground removal and clustering, 10 ms for tracking and fusion, and the rest as margin. Measure it on the real Orin from the first week, not at the end.

### Repository layout for the ML side

```text
ml/
  data/            # DVC-tracked datasets, split files, label schemas
  configs/         # model and training configs, one per experiment
  models/          # network definitions and custom ops
  train/           # training, evaluation and ablation scripts
  export/          # ONNX and TensorRT conversion, calibration sets
  eval/            # held-out set metrics, scenario tests, reports
  tools/           # auto-labeling, data selection, anonymization
```

Pick one detector per sensor and make it work end to end before trying a second architecture. Your Python, PyTorch and YOLOv8 background transfers directly here. The new parts for you will be 3D point-cloud models, TensorRT, and writing the C++ inference node.

## Path planning

Use a three-layer planner: route planning on the lane graph, a behavior layer that decides what to do, and a local motion planner that produces a drivable trajectory every 100 ms. Splitting it this way lets you test each layer alone and swap algorithms without rewriting the rest.

| Layer | Algorithm | Output | Rate |
| --- | --- | --- | --- |
| Route (global) | A\* or Dijkstra over the Lanelet2 routing graph | Ordered list of lanes from the pod's position to the destination station | On request, replans when blocked |
| Behavior | Behavior tree (BehaviorTree.CPP) or finite state machine | Mode: follow lane, approach station, yield, stop, pull over | 10 Hz |
| Motion, on lanes | Frenet-frame lattice sampling (Werling et al.), scored for clearance, comfort and progress | Collision-free path and speed profile | 10 Hz |
| Motion, free space | Hybrid A\* with Reeds-Shepp curves, then path smoothing | Maneuvers for docking at stations, U-turns and parking | On demand |
| Speed planning | Station-time (S-T) graph with acceleration and jerk limits | Speed profile that respects predicted obstacles | 10 Hz |

### Why these choices

- Lane-following with sampled Frenet trajectories is simple to debug and suits a pod that stays on mapped lanes. If you outgrow it, move to optimization-based planning later without changing the interfaces.
- Hybrid A\* respects the vehicle's turning radius, which plain grid A\* does not; you only need it near stations and in tight spaces.
- A behavior tree keeps rare situations (blocked lane, pedestrian crossing, obstacle that does not move) readable as separate branches, instead of a tangle of conditions.
- Nav2 (SmacPlannerHybrid plus the MPPI controller) is a valid shortcut for a first demo, but it was designed for 2D indoor robots; Autoware's planning modules fit a road-style vehicle better.

### Planner rules for a passenger vehicle

- Comfort limits are constraints, not goals: at most 1.5 m/s² acceleration, 2.5 m/s² for normal braking and 1.0 m/s³ jerk.
- Always keep a stopping option: the planner must be able to stop within the free, sensed distance ahead.
- Plan inside the localization uncertainty: if the covariance grows, widen the margins and slow down.
- When stuck for more than a set time (for example 30 s), request remote or operator help instead of improvising.

## Vehicle control and drive-by-wire

Steer with a lateral controller that tracks the planned path, control speed separately, and send both through a thin interface that the safety MCU can override. Start with Pure Pursuit to prove the loop, then move to linear MPC on a kinematic bicycle model once the pod tracks reliably.

| Function | Baseline | Target | Notes |
| --- | --- | --- | --- |
| Lateral control | Pure Pursuit or Stanley | Linear MPC (kinematic bicycle, CasADi or acados) | Add steering rate and angle limits; compensate steering actuator lag |
| Longitudinal control | PID with feedforward | PID plus a speed-profile tracker with jerk limit | Tune with a table of throttle, brake and deceleration measured on the real pod |
| Vehicle interface | CAN or analog drive-by-wire node | Same, with command checks | Validates every command (range, rate, age) before it reaches the actuators |
| Safety override | Safety MCU brake and steering enable | Same | Software control is only active while the MCU sees valid heartbeats |

### Interface rules

- Control runs at 50 to 100 Hz, in a real-time-priority node, with a fixed-size command message that includes a timestamp and a counter.
- If commands stop arriving for more than 100 ms, the MCU applies a controlled stop.
- Manual takeover (brake pedal, steering torque or a driver button) always wins immediately.
- Identify the vehicle first: measure wheelbase, steering ratio, maximum steering angle, actuator delay and brake response, and store them in one calibration file that both the controller and the simulator read.

## Software architecture and repository

Build on ROS 2 (Humble on Ubuntu 22.04, or the current long-term release you can support), write the real-time and heavy nodes in C++, and use Python for tools, evaluation and ML training. Run each subsystem as its own node or container with a defined message interface, so you can replay logged data through any one of them.

| Area | Choice |
| --- | --- |
| Middleware | ROS 2 with Cyclone DDS, tuned QoS per topic (sensor data best-effort, commands reliable) |
| Time and frames | PTP plus GNSS PPS; one TF tree: map, odom, base\_link, then each sensor |
| Languages | C++17 for localization, planning, control and inference; Python for tooling |
| Packaging | Docker images per subsystem, pinned versions, built in CI |
| Logging | rosbag2 with MCAP, always on while driving |
| Source control | One monorepo, git tags per released map, calibration and model set |
| Reused components | Autoware.Universe modules (NDT matcher, EKF, Lanelet2 tools), GTSAM, FAST-LIO2 or LIO-SAM, BehaviorTree.CPP |

### Repository layout

```text
ev_pod_autonomy/
  docs/                 # this design, ADRs, safety case, test reports
  vehicle/              # CAN interface, drive-by-wire node, safety MCU firmware
  sensing/              # drivers, time sync, calibration files
  mapping/              # offline SLAM, pose-graph, map build scripts
  localization/         # NDT matcher, ESKF, MCL init, health monitor
  perception/           # detectors (TensorRT nodes), ground removal, tracking
  prediction/           # constant-velocity and lane-based predictors
  planning/             # route, behavior tree, Frenet and Hybrid A*, speed
  control/              # Pure Pursuit, MPC, longitudinal controller
  simulation/           # CARLA or Autoware simulator scenarios, replay tools
  ml/                   # training and export (see ML section)
  maps/                 # versioned point cloud and Lanelet2 maps
  launch/               # launch files per mode: record, map, drive, replay
```

### Documentation habits that make this professional

- Write a short architecture decision record (ADR) for every major choice, such as why NDT over AMCL, with the alternatives and the test that would change your mind.
- Keep an interface specification for each topic and message, with units, frame, rate and failure behavior.
- Maintain a hazard log from day one and link each hazard to the test that covers it.
- Publish a test report after each milestone, with the data, the metric and the pass or fail result.
