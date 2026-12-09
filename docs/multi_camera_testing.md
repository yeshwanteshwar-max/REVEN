# Four-camera RAVEN perception test

## What this test does

`scripts/multi_camera_viewer.py` reads the front-center, front-left, front-right, and rear feeds concurrently, keeps the newest frame per stream, and runs one shared SegFormer model on the changed camera frames. The default inference batch size is four; it can be lowered for limited memory. The viewer presents a four-tile dashboard with camera name, frame sequence, host receive age, and timestamp-skew warning.

The current fusion output is a **source-preserving, time-checked semantic observation bundle**. It does not combine detections into common vehicle coordinates or estimate depth. The provisional mounting coordinates are not camera calibration. True spatial/multi-view fusion remains disabled until every camera has validated intrinsics/extrinsics, overlap and synchronization, and suitable geometry/depth assumptions. The code labels this limitation in the bundle and on screen.

## Hardware/source requirements

- Exactly four distinct camera sources are required for a four-view test. Each source must be accessible to OpenCV by the host operating system.
- USB webcams are configured by their OpenCV integer index or an OS device path accepted by OpenCV.
- Iriun Webcam can be used if the Iriun desktop receiver exposes its feed as an OpenCV camera device. A single Iriun connection provides one view; it does not create four independent views. To test four views, use four cameras/devices or combine one Iriun feed with three distinct USB/virtual-camera feeds.
- Camera indices are machine-specific and may change after reconnects. Stop other camera applications if they hold devices exclusively. Use powered USB hubs with adequate bandwidth/power; begin at 640×480.

Probe indices explicitly (this opens each candidate camera briefly):

```bash
python scripts/probe_camera_indices.py --max-index 8
# Windows fallback if the default backend does not open the device:
python scripts/probe_camera_indices.py --max-index 8 --backend dshow
```

A successful probe means one frame was read. It does not validate the camera calibration or guarantee sustained frame rate.

## Configure and run

Edit `config/cameras.yaml` and assign four unique sources. The `0,1,2,3` values in the sample file are illustrative, not measured device IDs. Example for one Iriun virtual device at index 2 and three USB cameras at indices 0, 1, and 3:

```yaml
cameras:
  front_center: {source: 2, enabled: true}
  front_left:   {source: 0, enabled: true}
  front_right:  {source: 1, enabled: true}
  rear:         {source: 3, enabled: true}
```

Run the camera dashboard with the Cityscapes baseline model:

```bash
python scripts/multi_camera_viewer.py --config config/cameras.yaml --device auto
```

Use a reviewed local RAVEN candidate if available:

```bash
python scripts/multi_camera_viewer.py \
  --config config/cameras.yaml \
  --model-id models/candidates/<version> \
  --device cuda
```

If GPU/CPU memory is constrained, reduce the model batch size (processing remains shared and each capture thread remains live):

```bash
python scripts/multi_camera_viewer.py --config config/cameras.yaml --device cpu --inference-batch-size 1
```

Press **Q** or **ESC** to close. Press **S** to save a dashboard screenshot. Add `--save` to write `output/annotated/four_camera_test.mp4`. Headless bounded smoke test (use video files in the config instead of camera IDs):

```bash
python scripts/multi_camera_viewer.py --config /path/to/test-cameras.yaml --device cpu --no-display --max-bundles 20
```

## Timing and fusion semantics

Capture threads timestamp frames when they arrive at the host using a monotonic clock. `max_host_receive_skew_ms` is a warning threshold for this arrival-time spread, not a camera hardware clock synchronization guarantee. USB buffering and Iriun/network transport may add unequal delay. Inspect `age_ms` and skew while testing; do not infer sub-frame synchronization from a green status.

The per-camera outputs retain their camera identity and are bundled only when frames are available. Cross-view object association, duplicate removal, projection to a common frame, and metric obstacle fusion are intentionally disabled. Do not feed this bundle into vehicle control or Nav2 as a world-coordinate obstacle map. Four monocular RGB feeds do not automatically provide metric depth.

## Troubleshooting

- **Camera startup fails:** verify four unique source values; close camera apps; try `probe_camera_indices.py`; check operating-system permissions and Iriun desktop receiver status.
- **Only one Iriun feed is present:** expected for a single Iriun camera connection. Add three distinct feeds or test four USB webcams.
- **`SYNC-WARN` or high frame age:** reduce capture resolution, USB bandwidth contention, or model batch size; check each source's transport latency. The host timestamp is an arrival timestamp only.
- **CUDA out-of-memory:** set `--inference-batch-size 1`, use a smaller camera resolution, or choose CPU if practical.
- **Slow display/inference:** SegFormer is run on each changed frame; this prototype has no frame-rate guarantee or ROS image transport. Reduce resolution/update rate or use an appropriate GPU.
- **Bad road/object predictions:** use a reviewed candidate trained on representative labeled data and verify camera view/calibration. This test does not recalibrate the model or prove safe perception.

## Architecture constraints

The four camera readers run independently in capture threads, and each reader thread owns teardown of its own OpenCV handle. One shared model instance performs inference in batches, avoiding concurrent calls into the same model. Results preserve each camera's view; the displayed dashboard is a visualization, not a fused panoramic image. Physical movement remains disabled by this workflow. Calibration, camera time synchronization, spatial perception validation, and an independent vehicle safety controller are required for any later autonomy integration.
