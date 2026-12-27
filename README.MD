# Computer Vision Human-Object Interaction (HOI) Detection

Real-time Human-Object Interaction (HOI) detection for four interaction classes: `throwing`, `catching`, `holding`, and `no_interaction`.

This repository provides a high-fidelity, multi-architecture HOI system supporting **Upgraded Two-Pass Parallel Perception**, **True Single-Backbone One-Pass Perception** (with teacher-student neck distillation), **DETR-Style Query HOI Transformers**, **Causal Streaming Video CNNs**, **Frame-Accurate Temporal Interval Supervision**, **100DOH Class-Agnostic Hand/Held-Object Fine-Tuning**, and a **Multi-Frame VLM Auto-Labeler & Evaluator**.

---

## Key Overhauls & Capabilities

### 1. Data & Temporal Supervision Overhaul
- **Frame-Accurate Interval Annotations (`intervals.json`)** — Eliminates 3-second clip-level label bleed (`no_interaction -> throwing -> no_interaction` or `no_interaction -> catching -> holding`):
  - **Live Recording Intervals (`data_collector.py`)**: Mark `[` (start) and `]` (end) or toggle `A` during webcam recording to save frame-accurate `intervals.json` directly inside `clip_XXXX_frames/`.
  - **Auto-Segmentation (`dataset_tools.py --auto-intervals`)**: Automatically detects active throw/catch onset and completion frames across existing clips from kinematic energy & hand-object transitions.
  - **Interactive OpenCV Trimmer (`dataset_tools.py --trim`)**: Scrub clips frame-by-frame to refine `[start, end]` action boundaries visually.
- **Class-Agnostic 100DOH Hand + Held-Object Detector (`dataset_tools.py --train-100doh`)** — Converts 100 Days of Hands (100DOH) Pascal-VOC XML or YOLO annotations into a class-agnostic 2-class (`0: hand`, `1: held_object`) detector and fine-tunes YOLO so *any* arbitrary held item (keys, pen, wallet, Altoids tin, crumpled paper) is detected regardless of category.
- **Focal + Label-Smoothed Loss (`HOILoss`)** — Hard-example Focal modulation (`gamma = 1.5`) combined with class-frequency balancing and label smoothing (`0.08`).

### 2. Upgraded Two-Pass Model (`125-dim` 4-Stream Multi-Modal Fusion)
- **8-State Constant-Acceleration Kalman + Hungarian Tracker (`KalmanBoxTracker` in `hoi_kinematics.py`)** — Tracks `[cx, cy, w, h, vx, vy, ax, ay]` for all persons and fast ballistic objects using `scipy.optimize.linear_sum_assignment` (IoU + normalized center distance + motion consistency), surviving 3–6 frame motion-blur dropouts and supplying smooth velocity/acceleration estimates.
- **Hand Articulation & 100DOH Contact State (`HandStateAnalyzer`, `8d`)** — Uses **21-keypoint MediaPipe Hands** when installed (computing finger flexion curl + thumb-index pinch aperture) and automatically falls back to a built-in OpenCV YCrCb skin-contour + Sobel palm-compactness & hand-object IoU contact analyzer.
- **3D Camera-Axis (`Z`) Foreshortening & Scale-Velocity Lifting (`Depth3DEstimator`, `4d`)** — Lifts 2D detections into 2.5D/3D cues without an RGB-D sensor using forearm foreshortening (`arccos(len_2d / expected_forearm)`) and object apparent-scale rate `d(log sqrt(area))/dt` (`> 0` flying toward camera/catcher, `< 0` thrown away along the camera axis).
- **Backbone `P3` `RoIAlign` Visual Appearance Stream (`NeckRoIVisualPooler`, `32d`)** — Hooks layer 15 (`P3`, stride-8 high-res neck feature map) of the YOLO pose backbone and pools `7x7` `torchvision.ops.roi_align` visual descriptors over the active hand and object union region—capturing blurred/tilted held items even when bounding-box detectors flicker.
- **Learned Pairwise `<Person, Object>` Scorer (`PairwiseInteractionScorer`)** — Evaluates all `(person_i, object_j)` pairs in multi-person, multi-object scenes over 8 relational features (hand distance, palm IoU, track continuity, confidence, velocity coupling, containment, area ratio, closing speed).
- **4-Stream Cross-Modal `HybridHOIHead` (`--arch hybrid`, ~140.5K params)** — Dedicated encoders for `Pose (51d)`, `Interaction Geometry (16d)`, `3D Kinematics + Hand Contact (26d)`, and `Visual RoIAlign / Video (32d)` with cross-modal sigmoid gating, dual strictly-causal temporal paths (dilated 1D-TCN + Causal GRU), recency pooling, and MIL bag pooling. *(Seamlessly backward-compatible with legacy `81-dim` checkpoints).*

### 3. True Single-Backbone One-Pass Model & End-to-End Query Transformer
- **True Single-Backbone Perception (`--backend onepass`, `SingleBackboneOnePassBackend` in `hoi_onepass.py`)** — Runs **one** shared YOLO pose forward pass per frame, tapping `P3` (stride 8) + `P4` (stride 16) neck tensors into a lightweight anchor-free CenterNet-style `SharedNeckHeldObjectHead` while pooling `RoIAlign` visual features from the exact same `P3` tensor.
- **Self-Supervised Teacher-Student Knowledge Distillation (`dataset_tools.py --distill-onepass`)** — Distills held-object detection from a strong teacher detector (`yolov8s-worldv2.pt`, `yolo11s.pt`, or a 100DOH detector) onto `SharedNeckHeldObjectHead` (`checkpoints/onepass_obj_head.pt`) over your clip frames with zero manual bounding-box labeling.
- **End-to-End DETR-Style `QueryHOITransformer` (`--arch query_hoi`, ~241.2K params)** — Causal temporal self-attention encoder paired with `6` learned `<contact, verb>` interaction queries attending across the multi-modal sequence via cross-attention, plus an auxiliary contact-state head.
- **Hardware Export (`dataset_tools.py --export onnx|coreml`)** — Exports perception models to **ONNX** or **Apple CoreML** (Neural Engine / GPU) for minimal single-pass latency.

### 4. Multi-Frame VLM Teacher & Causal Streaming Video Branch ("Other Models")
- **Multi-Frame GLM VLM Auto-Labeler & Evaluator (`zai_hoi.py`)** — Builds a chronological **2x3 (6-frame) temporal contact sheet** per clip and queries `glm-4.6v` via `ZAI_API_KEY` with structured JSON output (`clip_label`, `confidence`, `active_panels`, `object_seen`) to auto-audit labels and write VLM-verified `intervals.json` (`--auto-label`) or benchmark `testing_frames/` (`--eval-dir`).
- **MoViNet-Style Async Causal Streaming Video Branch (`--video-stream`, `StreamingVideoBranch`)** — Lightweight `mobilenet_v3_small` backbone augmented with causal **Temporal Shift Module (TSM)** rolling buffers running in a **non-blocking background thread** (1-slot latest-crop inbox, zero main-loop stall; auto-placed on CPU when main perception runs on Apple MPS to avoid Metal contention, or on its own CUDA stream on NVIDIA GPUs).
- **Device-Aware Parallelism, Benchmarked Image Sizing, & Preallocated Tensor Reuse**:
  - **Device-Aware Thread Parallelism (`--parallel auto|on|off`)**: Automatically uses 2-thread CPU parallelism on `cpu`, dedicated `torch.cuda.Stream`s on `cuda`, and serial execution on Apple `mps` (preventing MPSGraph multi-thread command-queue stalls).
  - **Benchmarked Image Sizing (`--imgsz auto` or `--benchmark-imgsz --target-fps 25`)**: Benchmarks candidate resolutions (`192, 256, 320, 416`) on your active hardware and automatically picks the highest resolution meeting your target FPS budget.
  - **Zero-Allocation Hot Path**: Preallocates and reuses sequence, RoIAlign, pairwise-scorer, and video-branch input/normalization tensors across frames.

### 5. Interactive Studio UI (`hoi_ui.py`)
- Clickable bottom toolbar (`START` / `PAUSE` / `RESUME`, `SWITCH MODEL`, `ROI: ON/OFF`, `RESET`, `QUIT`) and live **Model Info & Telemetry** side panel (`Backend`, `Preset`, `Pose`, `Detector`, `HOI Head`, `Window T=10 F=125`, `Runtime`, `FPS`, `latency_ms`, tracked IDs, object visibility bar, and live class probability bars).
- One-click live switching across **4 built-in presets**: `YOLOv8n (Fast 2-Pass)`, `True 1-Pass (Shared Neck)`, `YOLO-World v2 (Open-Vocab)`, and `YOLO11s (Accurate 2-Pass)`.

---

## Project Structure

- `hoi_model.py` — `OnePassHOINet`, 4-stream `HybridHOIHead` & `HOIHead`, `PerceptionBackend` registry (`ultralytics` & `onepass`), `125-dim` multi-modal encoder, interval-aware `HOIDataset`, `Focal + Label-Smoothed HOILoss`, `HOITrainer`, and `HOIDetector`.
- `hoi_kinematics.py` — `KalmanBoxTracker` (8-state Constant-Acceleration Kalman + Hungarian assignment), `HandStateAnalyzer` (MediaPipe Hands + OpenCV palm/contact fallback), `Depth3DEstimator` (3D foreshortening & Z-closing speed), and `PairwiseInteractionScorer`.
- `hoi_onepass.py` — `NeckRoIVisualPooler` (`P3` `RoIAlign`), `SharedNeckHeldObjectHead`, `distill_shared_object_head`, `QueryHOITransformer` (`--arch query_hoi`), `StreamingVideoBranch` (`--video-stream`), and `export_perception_models`.
- `hoi_ui.py` — Mouse-interactive OpenCV Studio UI (`InteractiveHOIWindow`) with live 1-Pass / 2-Pass / Open-Vocab preset switching and telemetry HUD.
- `dataset_tools.py` — Frame-interval auto-segmenter (`--auto-intervals`), interactive OpenCV clip trimmer (`--trim`), 100DOH fine-tuning pipeline (`--train-100doh`), True 1-Pass distillation (`--distill-onepass`), ONNX/CoreML exporter (`--export`), and HMDB51 / local / manifest dataset importer.
- `zai_hoi.py` — Multi-frame (2x3 contact sheet) GLM VLM teacher, offline auto-labeler (`--auto-label`), and test-folder evaluator (`--eval-dir`).
- `test_hoi.py` — Main CLI for training/fine-tuning (`hybrid`, `query_hoi`, `tcn`) and running live interactive webcam or saved-folder inference.
- `hoi_pipeline.py` — Direct `OnePassHOINet` training and live interactive Studio CLI.
- `data_collector.py` — Webcam clip recorder (`90` frames @ `30` FPS) with live `[` / `]` / `A` action-interval marking (`intervals.json`).
- `frames_capture.py` — Utility for capturing unlabeled raw webcam frames into `testing_frames/`.

---

## Requirements

- **Python** 3.8+ (tested on Python 3.12)
- **Core packages**:
  ```bash
  pip install torch torchvision ultralytics opencv-python numpy scipy
  ```
- **Optional packages**:
  ```bash
  # 21-keypoint hand articulation (falls back to built-in OpenCV analyzer automatically if absent):
  pip install mediapipe

  # Open-vocabulary YOLO-World v2 + native macOS Keychain SSL certificates:
  pip install truststore git+https://github.com/ultralytics/CLIP.git

  # Hardware export (ONNX / Apple CoreML) & VLM Auto-Labeler:
  pip install onnx onnxruntime coremltools zai-sdk
  ```

> **Hardware acceleration:** All CLIs auto-select `mps` (Apple Silicon) -> `cuda` (NVIDIA GPU) -> `cpu`. Override anytime with `--device cpu|cuda|mps`.

---

## 1. Capture, Import, & Segment Training Data

### A. Record Local Webcam Clips with Live Interval Marking (`data_collector.py`)

```bash
python3 data_collector.py --label throwing --clips 20
python3 data_collector.py --label catching --clips 20
python3 data_collector.py --label holding --clips 20
python3 data_collector.py --label no_interaction --clips 20
```
- During recording, optionally press **`[`** when the throw/catch begins and **`]`** when it ends (or press **`A`** to toggle) to automatically write frame-accurate `intervals.json` into `clip_XXXX_frames/`.

### B. Auto-Segment or Visually Trim Existing Clips (`dataset_tools.py`)

```bash
# Automatically generate intervals.json for throwing/catching clips from motion & hand-object transitions:
python3 dataset_tools.py --auto-intervals --data data/

# Visually inspect or refine [start, end] intervals in an interactive OpenCV scrubber:
python3 dataset_tools.py --trim --data data/ --label catching

# Check local, public, and interval-annotated clip counts:
python3 dataset_tools.py --summary
```

### C. Auto-Label Clips Offline with the Multi-Frame VLM Teacher (`zai_hoi.py`)

```bash
export ZAI_API_KEY="your_zai_api_key"
python3 zai_hoi.py --auto-label data/ --write-intervals --max-clips 50
```

### D. Import Public Datasets & Fine-Tune a Class-Agnostic 100DOH Detector

```bash
# Download & import HMDB51 (throw / catch / holding / no_interaction) from Hugging Face:
python3 dataset_tools.py --dataset hmdb51 --max-per-class 35

# Import local video folders or CSV/JSON manifests (Kinetics, Charades, UCF101, SSv2):
python3 dataset_tools.py --dataset local --src /path/to/videos --label catching --tag kinetics
python3 dataset_tools.py --dataset manifest --src clips.csv --tag charades

# Fine-tune a class-agnostic `hand` + `held_object` YOLO detector on 100DOH:
python3 dataset_tools.py --train-100doh /path/to/100doh --det-model yolov8n.pt --device mps
```

---

## 2. Train & Distill the Models

### A. Train the 4-Stream `HybridHOIHead` (`--arch hybrid`, Recommended)

```bash
python3 test_hoi.py --train --arch hybrid --data data/ --epochs 40 --batch-size 16
```

### B. Train the End-to-End DETR-Style `QueryHOITransformer` (`--arch query_hoi`)

```bash
python3 test_hoi.py --train --arch query_hoi --data data/ \
  --checkpoint checkpoints/hoi_query.pt --epochs 45 --batch-size 16
```

### C. Distill & Train the True Single-Backbone One-Pass Model (`--backend onepass`)

```bash
# Step 1: Distill held-object detection from a teacher detector onto the pose backbone's P3+P4 neck
# (saves checkpoints/onepass_obj_head.pt with zero manual bbox annotations needed):
python3 dataset_tools.py --distill-onepass --data data/ \
  --pose-model yolov8n-pose.pt --det-model yolov8s-worldv2.pt --device mps

# Step 2: Train the HOI head using the single-backbone `onepass` backend:
python3 test_hoi.py --train --backend onepass --arch hybrid \
  --pose-model yolov8n-pose.pt --det-model checkpoints/onepass_obj_head.pt \
  --checkpoint checkpoints/hoi_onepass.pt --epochs 40
```

### D. Fine-Tune from Pretrained Weights (`--init-weights`) & Export (`--export`)

```bash
# Fine-tune from a public-pretrained checkpoint:
python3 test_hoi.py --train --arch hybrid --data data/ \
  --init-weights checkpoints/pretrained_public.pt \
  --checkpoint checkpoints/hoi_head.pt --lr 3e-4 --epochs 25

# Export perception weights to ONNX or Apple CoreML:
python3 dataset_tools.py --export onnx --pose-model yolov8n-pose.pt --det-model yolov8n.pt
```

---

## 3. Run Inference & Interactive Studio UI

### A. Standard Two-Pass Parallel Inference (with Auto-Benchmarked `imgsz`)

```bash
python3 test_hoi.py --live --checkpoint checkpoints/hoi_head.pt

# Auto-benchmark imgsz (192/256/320/416) for >= 25 FPS on your device:
python3 test_hoi.py --live --checkpoint checkpoints/hoi_head.pt --imgsz auto --target-fps 25
```

### B. True Single-Backbone One-Pass Inference (`--backend onepass`)

```bash
python3 test_hoi.py --live --backend onepass \
  --pose-model yolov8n-pose.pt \
  --det-model checkpoints/onepass_obj_head.pt \
  --checkpoint checkpoints/hoi_head.pt
```

### C. DETR-Style `QueryHOI` + Causal Streaming Video Branch (`--video-stream`)

```bash
python3 test_hoi.py --live --arch query_hoi --video-stream \
  --checkpoint checkpoints/hoi_query.pt
```

### D. Open-Vocabulary YOLO-World v2 or Class-Agnostic 100DOH Detector

```bash
# Open-vocabulary YOLO-World v2 (with automatic bare-hand/face false-positive suppression):
python3 test_hoi.py --live --checkpoint checkpoints/hoi_head.pt \
  --det-model yolov8s-worldv2.pt \
  --prompts "sports ball,cell phone,remote,bottle,cup,book,box,can,tin,pen,keys,wallet"

# Class-agnostic 100DOH held-object detector:
python3 test_hoi.py --live --checkpoint checkpoints/hoi_head.pt \
  --det-model checkpoints/yolo_100doh_held.pt
```

### E. Offline Folder Evaluation (`test_hoi.py --folder` or `zai_hoi.py --eval-dir`)

```bash
# Capture raw webcam test sequences into testing_frames/frame_folder_vid_<N>/:
python3 frames_capture.py

# Run local causal HOI detector on saved folder:
python3 test_hoi.py --folder --checkpoint checkpoints/hoi_head.pt

# Or evaluate saved test folders with the 6-frame GLM VLM teacher:
python3 zai_hoi.py --eval-dir testing_frames/
```

### Interactive Studio Controls (`hoi_ui.py`)
Click any bottom toolbar button or use keyboard shortcuts:
- **`START` / `PAUSE` / `RESUME`** (`SPACE`) — Start, pause, or resume live inference (`--start-paused` opens paused).
- **`SWITCH MODEL`** (`M`) — Cycle live between `YOLOv8n (Fast 2-Pass)`, `True 1-Pass (Shared Neck)`, `YOLO-World v2 (Open-Vocab)`, `YOLO11s (Accurate 2-Pass)`, and any custom CLI preset.
- **`ROI: ON/OFF`** — Toggle tight hand/wrist ROI cropping live.
- **`RESET`** (`R`) — Reset Kalman trackers, streaming video shift buffers, object coaster, and temporal buffers.
- **`QUIT`** (`Q` / `ESC`) — Exit cleanly.
- **`S`** — Save an annotated Studio screenshot (`hoi_XXXXXX.jpg`).

---

## 4. Backward Compatibility & Upgrading

- **Seamless Checkpoint Loading:** Checkpoints store `"arch"` (`hybrid`, `query_hoi`, or `tcn`), `"in_dim"` (`125` or legacy `81`), `"d_model"`, and `"seq_len"` (`10`). `OnePassHOINet` automatically slices `seq[:, :head.in_dim]` so existing `81-dim` checkpoints run out-of-the-box while newly trained checkpoints unlock the full `125-dim` 4-stream representation.
- **Versioned Feature Cache:** `data/.hoi_cache/` isolates cached `.npz` trajectories under `v4_overhaul_*` keys by backend, pose/det weights, prompts, and `imgsz`, so upgrading never collides with older `81-dim` caches.
