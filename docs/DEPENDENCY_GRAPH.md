# RAVEN v2 implementation dependency graph

This graph distinguishes implemented software from planned or disabled components. The four-camera test harness is a local OpenCV application, not ROS 2 bringup.

## Current four-camera perception and ML flow

```mermaid
flowchart LR
  C1[Front-center OpenCV source] --> T[Independent capture threads]
  C2[Front-left OpenCV source] --> T
  C3[Front-right OpenCV source] --> T
  C4[Rear OpenCV source] --> T
  T --> L[Latest frame per camera + host monotonic receive timestamp]
  L --> S[Host receive skew / staleness monitor]
  S --> B[Shared SegFormer model, configurable inference batches]
  B --> P[Per-camera semantic masks and pixel-space geometry]
  P --> O[Source-preserving observation bundle]
  O --> D[2×2 dashboard / optional video]
  CAL[Calibrated intrinsics and extrinsics] -. absent; required for geometry .-> F[Spatial cross-view fusion disabled]
  DATA[Sequence-disjoint labeled images/masks] --> V[Dataset validator]
  V --> TRAIN[Offline SegFormer fine-tuning]
  TRAIN --> MET[Validation checkpoint selection + held-out test metrics]
  MET --> ART[Versioned candidate artifact]
  ART -. explicit local review only .-> B
```

Capture runs on one reader thread per source and retains only the newest frame, avoiding stale unbounded queues. One shared inference instance is called sequentially in batches; the model is not invoked concurrently from camera threads. Timestamps measure host frame-arrival time, not exposure or hardware clock time. The bundle retains camera identity; it does not merge objects, estimate metric depth, or produce a vehicle-frame obstacle map.

## Current software safety boundary

```mermaid
flowchart LR
  N[Perception output] --> Q[Human/offline review]
  NAV[Future navigation proposal] -. not integrated .-> G[Software safety supervisor]
  HARD[Independent hardware E-stop and motor-disable required] -. absent from prototype .-> ACT[Physical actuators]
  G -. no motor connection .-> ACT
```

The current four-camera viewer is not connected to the safety supervisor or actuators. No model confidence, camera bundle, or learned policy authorizes movement.

## Not yet implemented/validated for the physical JEV–RAVEN vehicle

- ROS 2 Jazzy four-camera drivers, `CameraInfo`, hardware timestamps, calibrated TF, and synchronized camera transport.
- Camera calibration workflow deployment and validated extrinsic files for all four positions.
- Metric multi-view geometry, stereo/depth, obstacle association and common-frame obstacle fusion.
- Four-wheel-steering odometry/control, motor driver interfaces, STM32 ultrasonic bridge, IMU/encoder/steering feedback drivers, EKF, Nav2, collision monitor, Gazebo, and a complete JEV decision node.
- A safety-rated E-stop/watchdog/motor-disable path and physical commissioning.

These items require measured vehicle geometry, identified hardware, validated ROS/Jazzy packages, and staged simulation/commissioning before physical motion.
