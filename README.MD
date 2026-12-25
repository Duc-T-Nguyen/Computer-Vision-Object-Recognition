# Computer Vision Human-Object Interaction (HOI) Detection

Real-time Human-Object Interaction (HOI) detection for four interaction classes: `throwing`, `catching`, `holding`, and `no_interaction`.

`OnePassHOINet` pairs a pluggable, parallel **pose + hand-centered ROI object perception backend** (`PerceptionBackend` — supporting YOLOv8, YOLO11, RT-DETR, YOLO-World v2, and YOLOE) with a strictly causal **Multi-Stream Cross-Modal Temporal Action Head** (`HybridHOIHead`, ~65.9K params) operating over a rolling 10-frame window (`SEQ_LEN = 10`, `FEAT_DIM = 81`) of person-centered, torso-scale-invariant pose, extrapolated palm/hand geometry, and real frame-to-frame catch/throw kinematics.

---

## Key Capabilities

- **Interactive Studio UI (`hoi_ui.py`)** — Clickable toolbar (`START` / `PAUSE` / `RESUME`, `SWITCH MODEL`, `ROI: ON/OFF`, `RESET`, `QUIT`) plus a live **Model Info & Telemetry** side panel showing active weights, architecture, parameter count, FPS, latency, track IDs, object visibility, and class probability bars.
- **Pluggable Parallel Perception (`PerceptionBackend`)** — Runs pose estimation and tight hand/wrist-ROI object detection concurrently at `imgsz=320` with a background latest-frame camera thread (`LatestFrameCamera`) for zero buffer lag.
- **Multi-Stream `HybridHOIHead` (`--arch hybrid`)** — Separate `Pose (51d)`, `Interaction (16d)`, and `Kinematics (14d)` encoders with cross-modal sigmoid gating, dual causal temporal paths (multi-scale dilated 1D-TCN + Causal GRU), recency pooling (`h[:, -1]`), and Multiple Instance Learning (MIL) bag pooling (`--arch tcn` also supported).
- **Wrist-Angle & Occlusion Robustness** — Extrapolates palm/hand centers (`wrist + 0.42 * (wrist - elbow)`), bridges brief wrist-tilt detector dropouts via NCC template matching (`HandObjectCoaster`), suppresses empty-hand false positives (e.g., hand to face), and enforces stationary hand-contact consistency.
- **Public Dataset Import & Transfer Learning (`dataset_tools.py`)** — Auto-downloads and maps **HMDB51** from Hugging Face (or imports local folders / CSV/JSON manifests from Kinetics, Charades, UCF101, SSv2), balances public and local clips via `WeightedRandomSampler` (`--public-weight`), and supports fine-tuning from pretrained weights (`--init-weights`).

---

## Project Structure

- `hoi_model.py` — `OnePassHOINet`, `HybridHOIHead` & `HOIHead`, `PerceptionBackend` adapter/registry (`UltralyticsDualBackend`), `LatestFrameCamera`, `BoxTracker`, `HandObjectCoaster`, invariant 81-dim feature encoder, clip-level `HOIDataset`, `HOITrainer`, and `HOIDetector`.
- `hoi_ui.py` — Mouse-interactive OpenCV dashboard (`InteractiveHOIWindow`) with clickable buttons, live model hot-swapping, and telemetry HUD.
- `dataset_tools.py` — Public dataset downloader/importer (HMDB51, local video folders, CSV/JSON manifests) and dataset summary CLI.
- `test_hoi.py` — Main CLI for training/fine-tuning the HOI head and running live interactive webcam or saved-folder inference.
- `hoi_pipeline.py` — Alternate live interactive webcam & training CLI built directly around `OnePassHOINet`.
- `data_collector.py` — Webcam recording tool for capturing labeled 3-second clips (`90` frames @ `30` FPS) organized by HOI class.
- `frames_capture.py` — Utility for capturing unlabeled raw webcam frames into `testing_frames/` for offline evaluation.
- `checkpoints/` — Saved model weights (default: `checkpoints/hoi_head.pt`; stores `"arch"` metadata for automatic reload).
- `data/` — Local (`clip_*`) and public (`pub_*`) training clips organized by class, `metadata.json`, and the backend-isolated `.hoi_cache/` trajectory/feature cache.
- `testing_frames/` — Raw captured frame folders (`frame_folder_vid_<N>/`) for offline testing.
- `yolov8n-pose.pt`, `yolov8n.pt`, `yolov8s-worldv2.pt` — Local YOLO pose, COCO detection, and open-vocabulary weights.

---

## Requirements

- **Python** 3.8+ (tested on Python 3.12)
- **Webcam** (for live capture/inference)
- **Core packages**:
  - `torch`
  - `ultralytics`
  - `opencv-python`
  - `numpy`

Install core dependencies:

```bash
pip install torch ultralytics opencv-python numpy
```

*(Optional — for open-vocabulary YOLO-World models and native macOS Keychain SSL certificates):*

```bash
pip install truststore git+https://github.com/ultralytics/CLIP.git
```

> **Hardware acceleration:** `test_hoi.py` and `hoi_pipeline.py` automatically select `mps` (Apple Silicon) → `cuda` (NVIDIA GPU) → `cpu`. Override anytime with `--device cpu|cuda|mps`.

---

## 1. Capture or Import Training Data

### A. Record Local Webcam Clips (`data_collector.py`)

Record labeled 3-second clips (`90` frames at `30` FPS) into `data/<label>/clip_XXXX_frames/`:

```bash
python3 data_collector.py --label throwing --clips 20
python3 data_collector.py --label catching --clips 20
python3 data_collector.py --label holding --clips 20
python3 data_collector.py --label no_interaction --clips 20
```

Or run interactively (`SPACE` to record, `Q` to quit):

```bash
python3 data_collector.py
```

**Recording tips for best generalization:**
- Vary camera distance, wrist/arm angle (waist, chest, and head height), left/right hands, lighting, and object sizes.
- Include ~10 `holding` clips while moving/tilting your hand around without releasing the object.
- Include ~10–15 hard-negative `no_interaction` clips with empty hands near your face/chin, waving, or clasping hands.

### B. Import Public Action Datasets (`dataset_tools.py`)

Augment your local recordings with diverse third-person clips (saved under `data/<class>/pub_<tag>_XXXX_frames/` with automatic YOLO person-visibility filtering):

```bash
# Inspect current local vs. public clip counts:
python3 dataset_tools.py --summary

# Download & import HMDB51 (throw / catch / holding / no_interaction) from Hugging Face:
python3 dataset_tools.py --dataset hmdb51 --max-per-class 35

# Import any local folder of .mp4/.avi/.mov videos (e.g. Kinetics / Charades / UCF101):
python3 dataset_tools.py --dataset local --src /path/to/videos --label catching --tag kinetics

# Import from a CSV (`video_path,label`) or JSON manifest:
python3 dataset_tools.py --dataset manifest --src clips.csv --tag charades
```

---

## 2. Train & Fine-Tune the Model

### Train `HybridHOIHead` (Recommended)

```bash
python3 test_hoi.py --train --arch hybrid --data data/ --epochs 40 --batch-size 16
```

*(Or import HMDB51 and train in one command):*

```bash
python3 dataset_tools.py --dataset hmdb51 --max-per-class 35 --train --epochs 40 --arch hybrid
```

### Fine-Tune from Pretrained Weights (`--init-weights`)

```bash
python3 test_hoi.py --train --arch hybrid --data data/ \
  --init-weights checkpoints/pretrained_public.pt \
  --checkpoint checkpoints/hoi_head.pt \
  --lr 3e-4 --epochs 25
```

### Train with Stronger Perception Models

```bash
python3 test_hoi.py --train --arch hybrid --data data/ --epochs 40 \
  --pose-model yolo11s-pose.pt --det-model yolo11s.pt
```

### What Happens During Training
1. **Backend-isolated trajectory & feature caching:** Extracts per-frame pose, extrapolated hand anchors, and tracked hand-ROI object boxes once per clip into `data/.hoi_cache/*.npz` (keyed by backend, model names, prompts, and `imgsz`), including precomputed `(N_frames, 81)` features. Subsequent epochs run in seconds.
2. **Clip-level stratified split (GroupKFold supported):** Splits **80% train / 20% validation** by `clip_id` (zero frame leakage across clips), with source-balanced `WeightedRandomSampler` (`--public-weight 0.65`) when mixing public (`pub_*`) and local (`clip_*`) clips.
3. **Physics-aware windowing, MIL bags & hard negatives:** Centers `catching` windows on peak closing speed and impact deceleration (excluding post-catch holding), pools `3` sub-windows (`(3, 10, 81)`) via MIL attention + max pooling, applies `±22°` rotation, mirror flips with L/R keypoint swaps, `0.75×–1.25×` speed jitter, 1–4 frame dropout, and synthesizes **empty-hand hard negatives** (`18%` of `holding` windows with `obj_visible=0` relabeled to `no_interaction`).
4. **Regularization & early stopping:** Uses `Dropout(0.35)`, `AdamW(weight_decay=1e-2)`, `label_smoothing=0.08`, and `CosineAnnealingLR`, saving the checkpoint with the highest validation **macro-F1** (`patience = 12`).

### Training CLI Flags
- `--arch <hybrid|tcn>` — HOI temporal head architecture (default: `hybrid`).
- `--init-weights <path>` — Pretrained `.pt` checkpoint to initialize from before fine-tuning.
- `--public-weight <float>` — Sampling weight for `pub_*` clips relative to local clips (default: `0.65`).
- `--backend <name>` — Registered `PerceptionBackend` (default: `ultralytics`).
- `--pose-model <weights>` / `--det-model <weights>` — Ultralytics pose & object weights.
- `--prompts "a,b,c"` — Comma-separated open-vocabulary prompts for YOLO-World / YOLOE.
- `--imgsz <int>` — Perception input size (default: `320`).
- `--data <dir>`, `--epochs <N>`, `--batch-size <N>`, `--lr <float>`, `--checkpoint <path>`, `--device <cpu|cuda|mps>`.

---

## 3. Run the Model & Interactive UI

### Live Interactive Studio (`test_hoi.py` or `hoi_pipeline.py`)

```bash
python3 test_hoi.py --live --checkpoint checkpoints/hoi_head.pt
```

*(Start paused so you can inspect model info or switch presets before starting):*

```bash
python3 test_hoi.py --live --checkpoint checkpoints/hoi_head.pt --start-paused
```

*(Equivalent via `hoi_pipeline.py`):*

```bash
python3 hoi_pipeline.py --checkpoint checkpoints/hoi_head.pt
```

### Interactive UI Controls
Click any button on the bottom toolbar or use keyboard shortcuts:
- **`START` / `PAUSE` / `RESUME`** (`SPACE`) — Start, pause, or resume live detection.
- **`SWITCH MODEL`** (`M`) — Hot-swap live between `YOLOv8n (Fast)`, `YOLO-World v2 (Open-Vocab)`, `YOLO11s (Accurate)`, and any custom CLI model you launched with.
- **`ROI: ON/OFF`** — Toggle tight hand/wrist ROI cropping live.
- **`RESET`** (`R`) — Reset rolling temporal buffers, trackers, and object coaster.
- **`QUIT`** (`Q` / `ESC`) — Exit cleanly.
- Press **`S`** anytime to save a full-dashboard screenshot (`hoi_XXXXXX.jpg`).

### Running with Stronger or Open-Vocabulary Detectors

```bash
# YOLO11s (higher small-object & wrist accuracy):
python3 test_hoi.py --live --checkpoint checkpoints/hoi_head.pt \
  --pose-model yolo11s-pose.pt --det-model yolo11s.pt

# RT-DETR object detector:
python3 test_hoi.py --live --checkpoint checkpoints/hoi_head.pt --det-model rtdetr-l.pt

# YOLO-World v2 open-vocabulary detection (includes automatic body-part FP suppression):
python3 test_hoi.py --live --checkpoint checkpoints/hoi_head.pt \
  --det-model yolov8s-worldv2.pt \
  --prompts "sports ball,cell phone,remote,bottle,cup,book,box,can,tin,pen,keys"
```

### Offline Evaluation on Saved Frame Folders

```bash
# 1. Capture raw test frames into testing_frames/frame_folder_vid_<N>/:
python3 frames_capture.py

# 2. Evaluate on the most recent folder (or pass an explicit folder path):
python3 test_hoi.py --folder --checkpoint checkpoints/hoi_head.pt
python3 test_hoi.py --folder testing_frames/frame_folder_vid_1 --checkpoint checkpoints/hoi_head.pt
```
- Press **`SPACE`** to pause/resume and **`Q`** to quit.

---

## 4. Upgrading from Older Versions

If you are updating from an earlier revision of this repository:

1. **Update dependencies:**
   ```bash
   pip install torch ultralytics opencv-python numpy
   ```
   *(If using `--det-model yolov8s-worldv2.pt` on macOS and encountering Python SSL certificate errors, `hoi_model.py` automatically falls back to verified macOS `curl` + SHA-256 verification for CLIP weights; installing `pip install truststore` also enables native macOS Keychain TLS across Python).*
2. **Retrain legacy checkpoints:**
   - Checkpoints now store `"arch"` (`hybrid` or `tcn`), `"in_dim"` (`81`), and `"seq_len"` (`10`) and auto-configure on load.
   - Very old checkpoints from the 78-dim or single-frame 2-token Transformer (`hoi_epoch030.pt`) have incompatible input dimensions and should be retrained:
     ```bash
     rm -f checkpoints/hoi_head.pt checkpoints/hoi_epoch*.pt
     python3 test_hoi.py --train --arch hybrid --data data/ --epochs 40 --batch-size 16
     ```
   - Your existing `data/<class>/clip_XXXX_frames/` recordings remain **100% compatible**.
3. **Cache management:**
   - `data/.hoi_cache/` automatically isolates cache files by backend, pose/det weights, prompts, and `imgsz`. Only delete `data/.hoi_cache/` (`rm -rf data/.hoi_cache/`) if you manually add/delete frames inside an already-existing `clip_XXXX_frames/` folder.
