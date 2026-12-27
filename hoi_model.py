"""
hoi_model.py
============
Unified Human-Object Interaction (HOI) detection & temporal action model.

Key architectural fixes:
  1. Single unified `OnePassHOINet` interface (synced with both `hoi_pipeline.py`
     and `test_hoi.py`) wrapping frozen YOLO perception + a lightweight temporal
     action head (`HOIHead`).
  2. Person-centered, torso-scale-invariant pose + object + real kinematic
     features (no raw screen coordinates, no synthetic label-leaked velocity,
     no unused `CropCNN` crops).
  3. Lightweight multi-scale depthwise-separable 1D-TCN `HOIHead` (~30K params)
     with Temporal Attention Pooling over a rolling T-frame window (`SEQ_LEN=16`),
     replacing the ~340K-param single-frame 2-token Transformer and hardcoded
     geometry/state-machine overrides.
  4. Fixed `HOIDataset` that runs BOTH pose and object detection, caches raw
     per-clip trajectories on disk, performs stratified clip-level train/val
     splitting, uses motion-aware windowing for dynamic clips (`throwing`,
     `catching`), and applies sequence-level geometric/temporal augmentations.
"""

import hashlib
import json
import math
import os
import random
import shutil
import ssl
import subprocess
import threading
import urllib.error
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Protocol, Set, Tuple, runtime_checkable

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hoi_kinematics import (
    DEPTH_3D_DIM,
    HAND_STATE_DIM,
    VISUAL_ROI_DIM,
    Depth3DEstimator,
    HandStateAnalyzer,
    KalmanBoxTracker,
    PairwiseInteractionScorer,
)
from hoi_onepass import (
    NeckRoIVisualPooler,
    QueryHOITransformer,
    SharedNeckHeldObjectHead,
    StreamingVideoBranch,
)


# ══════════════════════════════════════════════════════════════
# Constants
# ══════════════════════════════════════════════════════════════
NUM_KP = 17
HOI_CLASSES = ["throwing", "catching", "holding", "no_interaction"]
NUM_HOI = len(HOI_CLASSES)
HOI_IDX = {c: i for i, c in enumerate(HOI_CLASSES)}
DYNAMIC_CLASSES = {HOI_IDX["throwing"], HOI_IDX["catching"]}

PERSON_CLS = 0
# Large static furniture / person classes excluded when allowing all COCO objects near wrists
IGNORED_COCO_CLASSES = {0, 56, 57, 59, 60, 62}  # person, chair, couch, bed, dining table, tv
OBJECT_CLASSES = [
    32,  # sports ball
    39,  # bottle
    41,  # cup
    45,  # bowl
    46,  # banana
    47,  # apple
    49,  # orange
    63,  # laptop
    64,  # mouse
    65,  # remote
    66,  # keyboard
    67,  # cell phone
    73,  # book
    74,  # clock
    76,  # scissors
    77,  # teddy bear
]
DEFAULT_OPEN_VOCAB_PROMPTS = [
    "sports ball", "ball", "cell phone", "remote", "bottle",
    "cup", "book", "box", "can", "tin", "pen", "keys", "wallet", "toy",
]
# Negative distractor prompts appended to YOLO-World/YOLOE so bare hands/faces
# aren't misclassified as handheld objects (filtered out via body-part suppression).
OPEN_VOCAB_NEG_PROMPTS = ["person", "face", "hand"]
BALL_CLS = 32

PERSON_CONF = 0.40
OBJECT_CONF = 0.12            # Standard COCO confidence threshold near hands
OPEN_VOCAB_CONF = 0.10        # Floor for YOLO-World/YOLOE paired with body-part suppression
YOLO_IMGSZ  = 320             # Faster inference (~2.2x fewer FLOPs than 480)
ROI_EXPAND  = 1.35            # Fallback person ROI expansion when wrists aren't visible
MIN_OBJ_PERSON_AREA_RATIO = 0.0018  # Allows small handheld items (~20x20 px) close to camera
MAX_OBJ_PERSON_AREA_RATIO = 0.55
WRIST_SEARCH_RATIO = 1.10     # Slightly wider to cover objects held outward at tilted wrist angles
MIN_OBJECT_CONF_FINAL = 0.12
MAX_HAND_COAST = 12           # Max frames to bridge wrist-tilt occlusion via NCC template matching

SEQ_LEN = 10       # Shorter rolling window (~0.33s at 30 FPS) for faster reaction
OBJECT_GRACE_DYNAMIC = 15  # Max frames without an object before suppressing throw/catch
BASE_FEAT_DIM = 81 # 51 (pose) + 16 (spatial/object) + 14 (2D kinematics)
FEAT_DIM = BASE_FEAT_DIM + HAND_STATE_DIM + DEPTH_3D_DIM + VISUAL_ROI_DIM  # 125 total multi-modal dims
D_MODEL = 64       # Compact hidden dim to prevent overfitting on small datasets

# COCO-17 left/right keypoint swap pairs for horizontal flip augmentation
KP_FLIP_PAIRS = [
    (1, 2), (3, 4), (5, 6), (7, 8),
    (9, 10), (11, 12), (13, 14), (15, 16),
]

COLORS = {
    "throwing":       (0,   0,   220),
    "catching":       (0,   180,  80),
    "holding":        (180, 160,   0),
    "no_interaction": (100, 100, 100),
    "ball":           (0,   165, 255),
    "skeleton":       (180, 180, 180),
    "wrist":          (255,   0, 220),
}

SKELETON_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (0, 5), (0, 6),
]


# ══════════════════════════════════════════════════════════════
# Result container & lightweight temporal probability smoother
# ══════════════════════════════════════════════════════════════
@dataclass
class HOIResult:
    hoi_class:       str   = "no_interaction"
    confidence:      float = 0.0
    scores:          dict  = field(default_factory=dict)
    person_bbox:     Optional[np.ndarray] = None
    ball_bbox:       Optional[np.ndarray] = None
    keypoints:       Optional[np.ndarray] = None
    frame_idx:       int   = 0
    person_track_id: Optional[int] = None
    object_track_id: Optional[int] = None
    object_label:    Optional[str] = None
    roi_bbox:        Optional[np.ndarray] = None
    latency_ms:      float = 0.0

    def __str__(self):
        sc = " ".join(f"{c}:{v:.2f}" for c, v in self.scores.items())
        return f"[{self.frame_idx:05d}] {self.hoi_class:<16} conf={self.confidence:.2f}  {sc}"


class TemporalSmoother:
    """
    Asymmetric fast-rise / slow-fall EMA smoother over predicted probabilities.
    Dynamic classes (`throwing`, `catching`) rise quickly (`alpha_rise=0.80`) for
    instant reaction and decay gently (`alpha_fall=0.35`) to avoid flicker.
    """
    def __init__(
        self,
        alpha: Optional[float] = None,
        alpha_rise: float = 0.80,
        alpha_fall: float = 0.35,
        alpha_std: float = 0.50,
    ):
        self.alpha_rise = alpha_rise
        self.alpha_fall = alpha_fall
        self.alpha_std = alpha if alpha is not None else alpha_std
        self.smoothed = {c: 1.0 / NUM_HOI for c in HOI_CLASSES}

    def update(self, scores: dict) -> dict:
        for c in HOI_CLASSES:
            new_s = scores.get(c, 0.0)
            old_s = self.smoothed[c]
            if c in ("throwing", "catching"):
                a = self.alpha_rise if new_s > old_s else self.alpha_fall
            else:
                a = self.alpha_std
            self.smoothed[c] = a * new_s + (1.0 - a) * old_s
        t = sum(self.smoothed.values()) + 1e-9
        self.smoothed = {c: v / t for c, v in self.smoothed.items()}
        return dict(self.smoothed)

    def reset(self):
        self.smoothed = {c: 1.0 / NUM_HOI for c in HOI_CLASSES}


# ══════════════════════════════════════════════════════════════
# Lightweight IoU + Motion Box Tracker (Person & Object Tracking)
# ══════════════════════════════════════════════════════════════
class BoxTracker:
    """
    Zero-dependency multi-box tracker using IoU + constant-velocity center
    proximity. Maintains stable integer `track_id`s across frames so velocities
    and temporal buffers never jump between different people or objects.
    """
    def __init__(self, iou_thresh: float = 0.25, max_dist_ratio: float = 1.8, max_age: int = 8):
        self.iou_thresh = iou_thresh
        self.max_dist_ratio = max_dist_ratio
        self.max_age = max_age
        self._next_id = 1
        self._tracks: Dict[int, dict] = {}

    def reset(self):
        self._next_id = 1
        self._tracks.clear()

    @staticmethod
    def _center_size(bbox: np.ndarray) -> Tuple[float, float, float]:
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        diag = max(math.hypot(bbox[2] - bbox[0], bbox[3] - bbox[1]), 12.0)
        return cx, cy, diag

    def update(self, detections: List[dict]) -> List[dict]:
        """Assign stable `track_id` in-place to each detection dict (must have 'bbox')."""
        # Predict current centers from simple constant-velocity model
        pred_boxes: Dict[int, np.ndarray] = {}
        for tid, tr in self._tracks.items():
            vx, vy = tr["vel"]
            b = tr["bbox"]
            pred_boxes[tid] = np.array([b[0] + vx, b[1] + vy, b[2] + vx, b[3] + vy], dtype=np.float32)

        unmatched_tracks = set(self._tracks.keys())
        unmatched_dets = set(range(len(detections)))
        matches: List[Tuple[int, int]] = []

        # Score every (track, det) pair by IoU + normalized center closeness
        if unmatched_tracks and unmatched_dets:
            pairs = []
            for tid in unmatched_tracks:
                pb = pred_boxes[tid]
                pcx, pcy, pdiag = self._center_size(pb)
                for di in unmatched_dets:
                    db = detections[di]["bbox"]
                    iou = _iou(pb, db)
                    dcx, dcy, ddiag = self._center_size(db)
                    scale = max(pdiag, ddiag)
                    dist_norm = math.hypot(dcx - pcx, dcy - pcy) / scale
                    if iou >= self.iou_thresh or dist_norm <= self.max_dist_ratio:
                        score = iou + max(0.0, 1.0 - dist_norm / self.max_dist_ratio) * 0.5
                        pairs.append((score, tid, di))

            pairs.sort(key=lambda x: x[0], reverse=True)
            for _, tid, di in pairs:
                if tid in unmatched_tracks and di in unmatched_dets:
                    matches.append((tid, di))
                    unmatched_tracks.remove(tid)
                    unmatched_dets.remove(di)

        # Update matched tracks
        for tid, di in matches:
            det = detections[di]
            old_cx, old_cy, _ = self._center_size(self._tracks[tid]["bbox"])
            new_cx, new_cy, _ = self._center_size(det["bbox"])
            old_vx, old_vy = self._tracks[tid]["vel"]
            vx = 0.6 * (new_cx - old_cx) + 0.4 * old_vx
            vy = 0.6 * (new_cy - old_cy) + 0.4 * old_vy
            self._tracks[tid] = {"bbox": det["bbox"].copy(), "vel": (vx, vy), "age": 0}
            det["track_id"] = tid

        # Create new tracks for unmatched detections
        for di in unmatched_dets:
            tid = self._next_id
            self._next_id += 1
            det = detections[di]
            self._tracks[tid] = {"bbox": det["bbox"].copy(), "vel": (0.0, 0.0), "age": 0}
            det["track_id"] = tid

        # Age out missed tracks
        for tid in list(unmatched_tracks):
            self._tracks[tid]["age"] += 1
            if self._tracks[tid]["age"] > self.max_age:
                del self._tracks[tid]

        return detections


# Official OpenAI CLIP ViT-B/32 URL & SHA-256 (used by Ultralytics YOLO-World)
_CLIP_VITB32_URL = (
    "https://openaipublic.azureedge.net/clip/models/"
    "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt"
)
_CLIP_VITB32_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"


def _configure_ssl_certs():
    """
    Ensure Python's SSL stack uses trusted CA certificates on macOS:
      1. Prefer `truststore` (native macOS Keychain / OS trust store) if installed.
      2. Otherwise set `SSL_CERT_FILE` to `certifi.where()` when unset.
    TLS verification always remains strictly enabled.
    """
    try:
        import truststore  # type: ignore
        truststore.inject_into_ssl()
        return
    except Exception:
        pass
    if not os.environ.get("SSL_CERT_FILE"):
        try:
            import certifi
            os.environ["SSL_CERT_FILE"] = certifi.where()
        except Exception:
            pass


def _download_clip_via_system_curl() -> bool:
    """
    Populate `~/.cache/clip/ViT-B-32.pt` using the OS `curl` binary (which uses
    macOS Keychain TLS verification natively) and verify its official SHA-256.
    """
    cache_dir = Path.home() / ".cache" / "clip"
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / "ViT-B-32.pt"
    if target.exists():
        h = hashlib.sha256(target.read_bytes()).hexdigest()
        if h == _CLIP_VITB32_SHA256:
            return True

    curl_bin = shutil.which("curl")
    if not curl_bin:
        return False

    tmp_path = target.with_suffix(".pt.part")
    print("[HOI] Python urllib hit an SSL cert error downloading CLIP ViT-B/32; "
          "retrying with OS curl (native Keychain TLS + SHA-256 check)...")
    res = subprocess.run(
        [curl_bin, "-fSL", "--retry", "2", "-o", str(tmp_path), _CLIP_VITB32_URL],
        check=False,
    )
    if res.returncode != 0 or not tmp_path.exists():
        tmp_path.unlink(missing_ok=True)
        return False

    digest = hashlib.sha256(tmp_path.read_bytes()).hexdigest()
    if digest != _CLIP_VITB32_SHA256:
        tmp_path.unlink(missing_ok=True)
        print("[HOI] Downloaded CLIP file failed SHA-256 verification; discarded.")
        return False

    tmp_path.replace(target)
    print(f"[HOI] Verified & cached CLIP weights → {target}")
    return True


def _load_det_model(yolo_det_path: str, det_prompts: Optional[List[str]] = None):
    """
    Load an Ultralytics object detector (`YOLO`, `YOLOWorld`, `YOLOE`, or `RTDETR`).
    Auto-configures open-vocab prompts + negative body-part distractor prompts
    (`person`, `face`, `hand`) for YOLO-World / YOLOE with safe macOS SSL cert
    resolution for CLIP text-encoder weights.
    Returns `(model, is_open_vocab, neg_class_ids)`.
    """
    _configure_ssl_certs()
    import ultralytics

    low = yolo_det_path.lower()
    is_world = "world" in low
    is_yoloe = "yoloe" in low
    is_open_vocab = is_world or is_yoloe

    if is_world and hasattr(ultralytics, "YOLOWorld"):
        model = ultralytics.YOLOWorld(yolo_det_path)
    elif is_yoloe and hasattr(ultralytics, "YOLOE"):
        model = ultralytics.YOLOE(yolo_det_path)
    elif "rtdetr" in low and hasattr(ultralytics, "RTDETR"):
        model = ultralytics.RTDETR(yolo_det_path)
    else:
        model = ultralytics.YOLO(yolo_det_path)

    neg_class_ids: Set[int] = set()
    prompts = list(det_prompts) if det_prompts else (list(DEFAULT_OPEN_VOCAB_PROMPTS) if is_open_vocab else None)
    if prompts and hasattr(model, "set_classes"):
        # Append negative body-part prompts (person/face/hand) to suppress bare-fist false positives
        neg_to_add = [p for p in OPEN_VOCAB_NEG_PROMPTS if p not in prompts]
        full_prompts = prompts + neg_to_add
        neg_class_ids = set(range(len(prompts), len(full_prompts)))
        try:
            model.set_classes(full_prompts)
        except (ssl.SSLCertVerificationError, urllib.error.URLError) as e:
            if "CERTIFICATE_VERIFY_FAILED" in str(e) and _download_clip_via_system_curl():
                model.set_classes(full_prompts)
            else:
                raise RuntimeError(
                    "SSL certificate verification failed while downloading CLIP text encoder "
                    "for open-vocabulary detection.\n"
                    "Fix options on macOS:\n"
                    "  1. `pip install truststore` (lets Python use macOS Keychain certificates)\n"
                    "  2. Run `/Applications/Python 3.12/Install Certificates.command`\n"
                    f"  3. Set `SSL_CERT_FILE` to your trusted CA bundle.\n"
                    f"Original error: {e}"
                ) from e
        print(f"[HOI] Open-vocab prompts configured ({len(prompts)} objects + {len(neg_to_add)} body-part filters): {prompts}")
    return model, is_open_vocab, neg_class_ids


# ══════════════════════════════════════════════════════════════
# Pluggable PerceptionBackend Adapter & Registry
# ══════════════════════════════════════════════════════════════
@dataclass
class FrameDetections:
    """Standardized output of any PerceptionBackend for a single frame."""
    persons:       List[dict] = field(default_factory=list)
    objects:       List[dict] = field(default_factory=list)
    roi_bbox:      Optional[np.ndarray] = None
    visual_pooler: Optional[NeckRoIVisualPooler] = None


@runtime_checkable
class PerceptionBackend(Protocol):
    """Protocol implemented by all pluggable pose + object perception backends."""
    name: str
    cache_id: str

    def detect(
        self,
        frame_bgr: np.ndarray,
        roi_bbox: Optional[Tuple[int, int, int, int]] = None,
        debug: bool = False,
    ) -> FrameDetections:
        ...

    def close(self) -> None:
        ...


def resolve_device_parallelism(
    device: str = "cpu",
    parallel: "bool | str" = "auto",
) -> Tuple[bool, str]:
    """
    Choose thread/stream parallelism strategy based on the execution device:
      - `cpu`  : multi-threaded (`ThreadPoolExecutor`) for parallel pose + det
      - `cuda` : multi-threaded with dedicated `torch.cuda.Stream` per model
      - `mps`  : sequential (`False`) on Apple Metal to avoid MPSGraph thread
                 contention and command-queue stalls
    Pass `parallel=True` or `parallel=False` to explicitly override `"auto"`.
    """
    dev_type = str(device).split(":")[0].lower()
    if isinstance(parallel, str):
        p_norm = parallel.strip().lower()
        if p_norm in ("auto", ""):
            if dev_type == "mps":
                return False, "mps_serial"
            if dev_type == "cuda" and torch.cuda.is_available():
                return True, "cuda_streams"
            return True, "cpu_threads"
        elif p_norm in ("true", "1", "yes", "on"):
            return True, ("cuda_streams" if (dev_type == "cuda" and torch.cuda.is_available()) else "forced_threads")
        else:
            return False, "serial"
    if parallel:
        return True, ("cuda_streams" if (dev_type == "cuda" and torch.cuda.is_available()) else "cpu_threads")
    return False, "serial"


def _sync_device(device: str) -> None:
    dev_type = str(device).split(":")[0].lower()
    if dev_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif dev_type == "mps" and hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.synchronize()


def benchmark_perception_imgsz(
    backend: "PerceptionBackend",
    candidates: Tuple[int, ...] = (192, 256, 320, 416),
    target_fps: float = 25.0,
    warmup: int = 2,
    iters: int = 5,
    sample_frame: Optional[np.ndarray] = None,
) -> Tuple[int, List[dict]]:
    """
    Benchmark candidate `imgsz` values on the active `PerceptionBackend` and
    device, selecting the highest resolution that meets `target_fps` (or the
    fastest candidate if none reaches `target_fps`). Updates `backend.imgsz`.
    """
    import time as _time
    if hasattr(backend, "ensure_loaded"):
        backend.ensure_loaded()
    frame = sample_frame if sample_frame is not None else np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    dev = getattr(backend, "device", "cpu")
    orig_imgsz = getattr(backend, "imgsz", YOLO_IMGSZ)
    budget_ms = 1000.0 / max(float(target_fps), 1.0)

    results: List[dict] = []
    print(f"\n[Benchmark] Benchmarking imgsz={list(candidates)} on [{backend.name}] device={dev} (target>={target_fps:.1f} FPS / <={budget_ms:.1f}ms)...")
    for sz in candidates:
        backend.imgsz = int(sz)
        for _ in range(max(1, warmup)):
            backend.detect(frame)
        _sync_device(dev)

        times_ms = []
        for _ in range(max(1, iters)):
            t0 = _time.perf_counter()
            backend.detect(frame)
            _sync_device(dev)
            times_ms.append((_time.perf_counter() - t0) * 1000.0)

        avg_ms = float(np.mean(times_ms))
        p95_ms = float(np.percentile(times_ms, 95))
        fps = 1000.0 / max(avg_ms, 1e-3)
        ok = avg_ms <= budget_ms
        results.append({"imgsz": int(sz), "avg_ms": avg_ms, "p95_ms": p95_ms, "fps": fps, "meets_target": ok})
        tag = "OK" if ok else "slow"
        print(f"  imgsz={sz:3d}  avg={avg_ms:6.1f}ms  p95={p95_ms:6.1f}ms  FPS={fps:5.1f}  [{tag}]")

    passing = [r for r in results if r["meets_target"]]
    if passing:
        chosen = max(passing, key=lambda r: r["imgsz"])
    else:
        chosen = min(results, key=lambda r: r["avg_ms"]) if results else {"imgsz": orig_imgsz, "avg_ms": 0.0, "fps": 0.0}

    best_sz = int(chosen["imgsz"])
    backend.imgsz = best_sz
    print(f"[Benchmark] Selected imgsz={best_sz} ({chosen['avg_ms']:.1f}ms / {chosen['fps']:.1f} FPS)\n")
    return best_sz, results


class UltralyticsDualBackend:
    """
    Device-aware dual-model Ultralytics backend implementing `PerceptionBackend`.
    Supports any Ultralytics pose model (`yolov8n-pose.pt`, `yolo11s-pose.pt`, ...)
    paired with any Ultralytics detector (`yolov8n.pt`, `yolo11s.pt`, `rtdetr-l.pt`,
    `yolov8s-worldv2.pt`, `yoloe-11s-seg.pt`, ...).

    Parallelism (`parallel="auto"`):
      - `cpu`  -> 2-thread `ThreadPoolExecutor`
      - `cuda` -> 2 threads with dedicated `torch.cuda.Stream`s
      - `mps`  -> serial execution (avoids Apple Metal thread contention)
    """
    def __init__(
        self,
        pose_model:  str = "yolov8n-pose.pt",
        det_model:   str = "yolov8n.pt",
        det_prompts: Optional[List[str]] = None,
        imgsz:       int = YOLO_IMGSZ,
        device:      str = "cpu",
        person_conf: float = PERSON_CONF,
        object_conf: float = OBJECT_CONF,
        parallel:    "bool | str" = "auto",
    ):
        self.pose_model_path = pose_model
        self.det_model_path = det_model
        self.det_prompts = list(det_prompts) if det_prompts else None
        self.imgsz = imgsz
        self.device = device
        self.person_conf = person_conf
        self.object_conf = object_conf
        self.parallel, self.parallel_mode = resolve_device_parallelism(device, parallel)

        self.name = f"ultralytics({Path(pose_model).stem}+{Path(det_model).stem})"
        prompt_sig = ",".join(self.det_prompts) if self.det_prompts else ""
        self.cache_id = (
            f"v4_overhaul_sz{imgsz}:{Path(pose_model).name}:"
            f"{Path(det_model).name}:{prompt_sig}"
        )

        self._yolo_pose = None
        self._yolo_det = None
        self._is_open_vocab = False
        self._neg_class_ids: Set[int] = set()
        self._vis_pooler = NeckRoIVisualPooler(out_dim=VISUAL_ROI_DIM)
        self._pool = ThreadPoolExecutor(max_workers=2) if self.parallel else None
        self._pose_stream = torch.cuda.Stream() if self.parallel_mode == "cuda_streams" else None
        self._det_stream = torch.cuda.Stream() if self.parallel_mode == "cuda_streams" else None

    def _run_pose(self, img: np.ndarray):
        if self._pose_stream is not None:
            with torch.cuda.stream(self._pose_stream):
                res = self._yolo_pose(
                    img, classes=[PERSON_CLS], conf=self.person_conf,
                    imgsz=self.imgsz, verbose=False, device=self.device,
                )
            self._pose_stream.synchronize()
            return res
        return self._yolo_pose(
            img, classes=[PERSON_CLS], conf=self.person_conf,
            imgsz=self.imgsz, verbose=False, device=self.device,
        )

    def _run_det(self, img: np.ndarray, conf: float):
        if self._det_stream is not None:
            with torch.cuda.stream(self._det_stream):
                res = self._yolo_det(
                    img, conf=conf, imgsz=self.imgsz,
                    verbose=False, device=self.device,
                )
            self._det_stream.synchronize()
            return res
        return self._yolo_det(
            img, conf=conf, imgsz=self.imgsz,
            verbose=False, device=self.device,
        )

    def ensure_loaded(self):
        if self._yolo_pose is not None and self._yolo_det is not None:
            return
        _configure_ssl_certs()
        from ultralytics import YOLO
        print(
            f"[HOI] Loading perception backend [{self.name}] "
            f"(imgsz={self.imgsz}, parallel={self.parallel} [{self.parallel_mode}])"
        )
        self._yolo_pose = YOLO(self.pose_model_path)
        self._vis_pooler.attach(self._yolo_pose)
        self._yolo_det, self._is_open_vocab, self._neg_class_ids = _load_det_model(
            self.det_model_path, self.det_prompts
        )

        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        if self._pool is not None:
            fp = self._pool.submit(self._run_pose, dummy)
            fd = self._pool.submit(self._run_det, dummy, self.object_conf)
            fp.result()
            fd.result()
        else:
            self._run_pose(dummy)
            self._run_det(dummy, self.object_conf)
        print("[HOI] Perception backend ready.")

    def detect(
        self,
        frame_bgr: np.ndarray,
        roi_bbox: Optional[Tuple[int, int, int, int]] = None,
        debug: bool = False,
    ) -> FrameDetections:
        self.ensure_loaded()
        H, W = frame_bgr.shape[:2]

        if roi_bbox is not None:
            rx1, ry1, rx2, ry2 = roi_bbox
            det_input = frame_bgr[ry1:ry2, rx1:rx2]
            det_offset = (rx1, ry1)
            roi_arr = np.array([rx1, ry1, rx2, ry2], dtype=np.float32)
        else:
            det_input = frame_bgr
            det_offset = (0, 0)
            roi_arr = None

        det_conf = OPEN_VOCAB_CONF if self._is_open_vocab else self.object_conf
        if self._pool is not None:
            fp = self._pool.submit(self._run_pose, frame_bgr)
            fd = self._pool.submit(self._run_det, det_input, det_conf)
            pose_r = fp.result()[0]
            det_r = fd.result()[0]
        else:
            pose_r = self._run_pose(frame_bgr)[0]
            det_r = self._run_det(det_input, det_conf)[0]

        if debug:
            print(f"\n--- Backend [{self.name}] roi={det_offset if roi_arr is not None else 'full'} ---")
            if det_r.boxes is not None and len(det_r.boxes):
                names = getattr(self._yolo_det, "names", {}) or {}
                for box in det_r.boxes:
                    cid = int(box.cls[0])
                    conf = float(box.conf[0])
                    lbl = names.get(cid, str(cid)) if isinstance(names, dict) else str(cid)
                    print(f"  det cls={cid:3d} ({lbl:<20}) conf={conf:.2f}")
            else:
                print("  det: (no detections)")

        # Open-vocab models assign class 0 to the first user prompt (e.g. "sports ball")
        # and trailing IDs (`_neg_class_ids`) to negative body-part distractors (`person`/`face`/`hand`).
        ignored = self._neg_class_ids if self._is_open_vocab else IGNORED_COCO_CLASSES
        names = getattr(self._yolo_det, "names", {}) or {}
        persons, objects = parse_yolo_detections(
            pose_r, det_r, H, W,
            det_offset=det_offset,
            ignored_classes=ignored,
            class_names=names if isinstance(names, dict) else None,
            min_conf_floor=det_conf,
            suppress_body_ids=(self._neg_class_ids if self._is_open_vocab else None),
        )
        return FrameDetections(
            persons=persons,
            objects=objects,
            roi_bbox=roi_arr,
            visual_pooler=self._vis_pooler,
        )

    def close(self) -> None:
        self._vis_pooler.detach()
        if self._pool is not None:
            self._pool.shutdown(wait=False)


class SingleBackboneOnePassBackend:
    """
    True One-Pass Shared-Backbone PerceptionBackend (`--backend onepass`):
    Runs ONLY ONE YOLO forward pass per frame (`pose_model`), extracting:
      1. Person boxes + 17 keypoints from the Pose head
      2. Class-agnostic `held_object` boxes from `SharedNeckHeldObjectHead`
         attached directly to the same `P3` + `P4` neck feature maps
      3. `RoIAlign` visual tokens from `P3` via `NeckRoIVisualPooler`
    """
    def __init__(
        self,
        pose_model:  str = "yolov8n-pose.pt",
        det_model:   str = "checkpoints/onepass_obj_head.pt",
        det_prompts: Optional[List[str]] = None,
        imgsz:       int = YOLO_IMGSZ,
        device:      str = "cpu",
        person_conf: float = PERSON_CONF,
        object_conf: float = 0.20,
        **kwargs,
    ):
        self.pose_model_path = pose_model
        self.obj_head_path = det_model if det_model.endswith(".pt") and "onepass" in det_model else "checkpoints/onepass_obj_head.pt"
        self.imgsz = imgsz
        self.device = device
        self.person_conf = person_conf
        self.object_conf = object_conf
        self.name = f"onepass({Path(pose_model).stem}+shared_p3p4)"
        self.cache_id = f"v4_onepass_sz{imgsz}:{Path(pose_model).name}:{Path(self.obj_head_path).name}"

        self._yolo_pose = None
        self._obj_head: Optional[SharedNeckHeldObjectHead] = None
        self._vis_pooler = NeckRoIVisualPooler(out_dim=VISUAL_ROI_DIM)

    def ensure_loaded(self):
        if self._yolo_pose is not None:
            return
        _configure_ssl_certs()
        from ultralytics import YOLO
        print(f"[HOI] Loading TRUE 1-Pass shared-backbone backend [{self.name}] (imgsz={self.imgsz})")
        self._yolo_pose = YOLO(self.pose_model_path)
        self._vis_pooler.attach(self._yolo_pose)

        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        self._yolo_pose(dummy, classes=[PERSON_CLS], conf=self.person_conf,
                        imgsz=self.imgsz, verbose=False, device=self.device)
        c_p3 = int(self._vis_pooler.latest_p3.shape[1]) if self._vis_pooler.latest_p3 is not None else 64
        c_p4 = int(self._vis_pooler.latest_p4.shape[1]) if self._vis_pooler.latest_p4 is not None else 128

        self._obj_head = SharedNeckHeldObjectHead(c_p3=c_p3, c_p4=c_p4).to(self.device)
        if os.path.exists(self.obj_head_path):
            ckpt = torch.load(self.obj_head_path, map_location=self.device, weights_only=False)
            state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
            self._obj_head.load_state_dict(state, strict=False)
            print(f"[HOI] Loaded distilled 1-pass held-object head ← {self.obj_head_path}")
        else:
            print(
                f"[HOI] Note: `{self.obj_head_path}` not distilled yet (run `python3 dataset_tools.py --distill-onepass`). "
                "Using untrained shared neck head."
            )
        self._obj_head.eval()

    def detect(
        self,
        frame_bgr: np.ndarray,
        roi_bbox: Optional[Tuple[int, int, int, int]] = None,
        debug: bool = False,
    ) -> FrameDetections:
        self.ensure_loaded()
        H, W = frame_bgr.shape[:2]

        # Single forward pass! Populates pose_r AND latest_p3 / latest_p4
        pose_r = self._yolo_pose(
            frame_bgr, classes=[PERSON_CLS], conf=self.person_conf,
            imgsz=self.imgsz, verbose=False, device=self.device,
        )[0]

        persons = []
        kp_data = pose_r.keypoints.data if pose_r.keypoints is not None else None
        kp_cursor = 0
        if pose_r.boxes is not None:
            for box in pose_r.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                bbox = np.array(box.xyxy[0].tolist(), dtype=np.float32)
                if cls == PERSON_CLS and conf >= self.person_conf:
                    kps = (
                        kp_data[kp_cursor].cpu().numpy().astype(np.float32)
                        if kp_data is not None and kp_cursor < len(kp_data)
                        else np.zeros((NUM_KP, 3), dtype=np.float32)
                    )
                    persons.append({"bbox": _clamp_bbox(bbox, W, H), "kps": kps, "conf": conf})
                kp_cursor += 1
        persons.sort(key=lambda p: (p["bbox"][2] - p["bbox"][0]) * (p["bbox"][3] - p["bbox"][1]), reverse=True)

        objects = []
        if self._obj_head is not None and self._vis_pooler.latest_p3 is not None and self._vis_pooler.latest_p4 is not None:
            p3 = self._vis_pooler.latest_p3.to(self.device)
            p4 = self._vis_pooler.latest_p4.to(self.device)
            objects = self._obj_head.decode_objects(p3, p4, W, H, conf_thresh=self.object_conf)

        if debug:
            print(f"\n--- 1-Pass [{self.name}] persons={len(persons)} held_objs={len(objects)} ---")

        return FrameDetections(
            persons=persons,
            objects=objects,
            roi_bbox=None,
            visual_pooler=self._vis_pooler,
        )

    def close(self) -> None:
        self._vis_pooler.detach()


PERCEPTION_BACKENDS: Dict[str, Callable[..., PerceptionBackend]] = {
    "ultralytics": UltralyticsDualBackend,
    "onepass": SingleBackboneOnePassBackend,
}


def register_perception_backend(name: str, factory: Callable[..., PerceptionBackend]) -> None:
    """Register a custom `PerceptionBackend` factory (e.g. RTMPose, MediaPipe, ONNX)."""
    PERCEPTION_BACKENDS[name.lower()] = factory


def create_perception_backend(
    backend_name: str = "ultralytics",
    pose_model:   str = "yolov8n-pose.pt",
    det_model:    str = "yolov8n.pt",
    det_prompts:  Optional[List[str]] = None,
    imgsz:        int = YOLO_IMGSZ,
    device:       str = "cpu",
    **kwargs,
) -> PerceptionBackend:
    key = backend_name.lower()
    if key not in PERCEPTION_BACKENDS:
        raise ValueError(
            f"Unknown perception backend '{backend_name}'. "
            f"Available: {sorted(PERCEPTION_BACKENDS.keys())}"
        )
    return PERCEPTION_BACKENDS[key](
        pose_model=pose_model,
        det_model=det_model,
        det_prompts=det_prompts,
        imgsz=imgsz,
        device=device,
        **kwargs,
    )


def estimate_hand_points(kps: Optional[np.ndarray], conf_thresh: float = 0.12) -> Dict[int, Tuple[float, float]]:
    """
    Estimate palm/hand centers for left (9) and right (10) hands by extrapolating
    `+0.42 * (wrist - elbow)` past each visible wrist along the forearm axis.
    Fixes wrist-angle bias when objects are gripped in the fingers/palm above or
    outward from the wrist joint.
    """
    hands: Dict[int, Tuple[float, float]] = {}
    if kps is None:
        return hands
    for el_i, wr_i in ((7, 9), (8, 10)):
        if float(kps[wr_i, 2]) > conf_thresh:
            wx, wy = float(kps[wr_i, 0]), float(kps[wr_i, 1])
            if float(kps[el_i, 2]) > 0.15:
                ex, ey = float(kps[el_i, 0]), float(kps[el_i, 1])
                hands[wr_i] = (wx + 0.42 * (wx - ex), wy + 0.42 * (wy - ey))
            else:
                hands[wr_i] = (wx, wy)
    return hands


class HandObjectCoaster:
    """
    Appearance-verified short-horizon bridge for held objects when wrist tilting
    causes YOLO to momentarily drop detections (up to `MAX_HAND_COAST` frames).
    - Anchors the last confirmed object to the nearest hand/wrist.
    - Verifies the predicted patch with normalized cross-correlation (NCC >= 0.48)
      so it NEVER activates on empty hands (e.g. hand to face) and drops
      immediately if the object is put down or hidden.
    """
    def __init__(self, max_coast: int = MAX_HAND_COAST, ncc_thresh: float = 0.48):
        self.max_coast = max_coast
        self.ncc_thresh = ncc_thresh
        self._tmpl: Optional[np.ndarray] = None
        self._anchor_side: Optional[int] = None
        self._offset: Tuple[float, float] = (0.0, 0.0)
        self._size: Tuple[float, float] = (40.0, 40.0)
        self._track_id: Optional[int] = None
        self._label: Optional[str] = None
        self._coast_count: int = 0

    def reset(self):
        self._tmpl = None
        self._anchor_side = None
        self._coast_count = 0

    @staticmethod
    def _extract_patch(gray: np.ndarray, bbox: np.ndarray) -> Optional[np.ndarray]:
        H, W = gray.shape[:2]
        x1 = max(0, int(bbox[0])); y1 = max(0, int(bbox[1]))
        x2 = min(W, int(bbox[2])); y2 = min(H, int(bbox[3]))
        if (x2 - x1) < 10 or (y2 - y1) < 10:
            return None
        return cv2.resize(gray[y1:y2, x1:x2], (24, 24), interpolation=cv2.INTER_AREA)

    def update(
        self,
        frame_bgr: np.ndarray,
        kps: np.ndarray,
        pbox: np.ndarray,
        chosen_obj: Optional[dict],
    ) -> Optional[dict]:
        H, W = frame_bgr.shape[:2]
        hands = estimate_hand_points(kps)
        person_w = max(float(pbox[2] - pbox[0]), 1.0)

        if chosen_obj is not None:
            bbox = chosen_obj["bbox"]
            ocx = (bbox[0] + bbox[2]) / 2.0
            ocy = (bbox[1] + bbox[3]) / 2.0
            best_side = None
            best_d = 1e9
            for side, (hx, hy) in hands.items():
                d = math.hypot(ocx - hx, ocy - hy)
                if d < best_d:
                    best_d, best_side = d, side

            if best_side is not None and best_d < person_w * 0.85:
                gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                patch = self._extract_patch(gray, bbox)
                if patch is not None and float(patch.std()) > 6.0:
                    self._tmpl = patch
                    self._anchor_side = best_side
                    hx, hy = hands[best_side]
                    self._offset = (ocx - hx, ocy - hy)
                    self._size = (max(float(bbox[2] - bbox[0]), 16.0), max(float(bbox[3] - bbox[1]), 16.0))
                    self._track_id = chosen_obj.get("track_id")
                    self._label = chosen_obj.get("label")
                    self._coast_count = 0
            else:
                self._coast_count = 0
            return chosen_obj

        # Detector missed: only coast if we previously locked an object onto a visible hand
        if self._tmpl is None or self._anchor_side not in hands or self._coast_count >= self.max_coast:
            self.reset()
            return None

        hx, hy = hands[self._anchor_side]
        pred_cx = hx + self._offset[0]
        pred_cy = hy + self._offset[1]
        ow, oh = self._size

        # Search locally around the hand-predicted object position using NCC
        pad_x = max(ow * 0.65, 36.0)
        pad_y = max(oh * 0.65, 36.0)
        sx1 = max(0, int(pred_cx - ow / 2.0 - pad_x))
        sy1 = max(0, int(pred_cy - oh / 2.0 - pad_y))
        sx2 = min(W, int(pred_cx + ow / 2.0 + pad_x))
        sy2 = min(H, int(pred_cy + oh / 2.0 + pad_y))

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        tw = max(12, int(round(ow)))
        th = max(12, int(round(oh)))
        if (sx2 - sx1) < tw + 2 or (sy2 - sy1) < th + 2:
            self.reset()
            return None

        search = gray[sy1:sy2, sx1:sx2]
        tmpl_scaled = cv2.resize(self._tmpl, (tw, th), interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(search, tmpl_scaled, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val < self.ncc_thresh:
            self._coast_count += 2
            if self._coast_count >= self.max_coast:
                self.reset()
            return None

        bx1 = float(sx1 + max_loc[0])
        by1 = float(sy1 + max_loc[1])
        bbox = _clamp_bbox(np.array([bx1, by1, bx1 + tw, by1 + th], dtype=np.float32), W, H)
        self._coast_count += 1
        # Gently adapt offset to follow wrist rotation
        ncx = (bbox[0] + bbox[2]) / 2.0
        ncy = (bbox[1] + bbox[3]) / 2.0
        self._offset = (0.7 * (ncx - hx) + 0.3 * self._offset[0], 0.7 * (ncy - hy) + 0.3 * self._offset[1])
        return {
            "bbox": bbox,
            "conf": float(max_val),
            "cls": -1,
            "label": f"{self._label or 'object'}~",
            "track_id": self._track_id,
            "coasted": True,
        }


def compute_person_wrist_roi(
    pbox: Optional[np.ndarray],
    kps: Optional[np.ndarray],
    W: int,
    H: int,
    expand: float = ROI_EXPAND,
    min_size: int = 200,
) -> Tuple[int, int, int, int]:
    """
    Compute a tight hand- & wrist-centered ROI crop [x1, y1, x2, y2] including
    extrapolated palm/hand points (`wrist + 0.42 * (wrist - elbow)`) so objects
    held above or outward at tilted wrist angles are never clipped by the ROI.
    """
    if pbox is None:
        return 0, 0, W, H

    px1, py1, px2, py2 = [float(v) for v in pbox]
    pw = max(px2 - px1, 1.0)
    ph = max(py2 - py1, 1.0)

    pts = []
    if kps is not None:
        for idx in (9, 10):
            if float(kps[idx, 2]) > 0.15:
                pts.append((float(kps[idx, 0]), float(kps[idx, 1])))
        for hx, hy in estimate_hand_points(kps).values():
            pts.append((hx, hy))

    if pts:
        wx1 = min(p[0] for p in pts)
        wy1 = min(p[1] for p in pts)
        wx2 = max(p[0] for p in pts)
        wy2 = max(p[1] for p in pts)
        margin = max(0.45 * pw, float(min_size) * 0.5)
        cx = (wx1 + wx2) / 2.0
        cy = (wy1 + wy2) / 2.0
        rw = max((wx2 - wx1) + 2.0 * margin, float(min_size))
        rh = max((wy2 - wy1) + 2.0 * margin, float(min_size))
    else:
        cx = (px1 + px2) / 2.0
        cy = (py1 + py2) / 2.0
        rw = max(pw * expand, float(min_size))
        rh = max(ph * expand, float(min_size))

    rx1 = max(0, int(math.floor(cx - rw / 2.0)))
    ry1 = max(0, int(math.floor(cy - rh / 2.0)))
    rx2 = min(W, int(math.ceil(cx + rw / 2.0)))
    ry2 = min(H, int(math.ceil(cy + rh / 2.0)))
    if (rx2 - rx1) < 32 or (ry2 - ry1) < 32:
        return 0, 0, W, H
    return rx1, ry1, rx2, ry2


# ══════════════════════════════════════════════════════════════
# Geometry & YOLO parsing helpers (shared between train & eval!)
# ══════════════════════════════════════════════════════════════
def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / (ua + 1e-6)


def _clamp_bbox(bbox: np.ndarray, W: int, H: int) -> np.ndarray:
    return np.array([
        max(0.0, float(bbox[0])), max(0.0, float(bbox[1])),
        min(float(W), float(bbox[2])), min(float(H), float(bbox[3])),
    ], dtype=np.float32)


def _box_dist(bbox: np.ndarray, cx: float, cy: float) -> float:
    return math.hypot((bbox[0] + bbox[2]) / 2.0 - cx, (bbox[1] + bbox[3]) / 2.0 - cy)


def parse_yolo_detections(
    pose_r,
    det_r,
    H: int,
    W: int,
    det_offset: Tuple[int, int] = (0, 0),
    ignored_classes: Optional[Set[int]] = None,
    class_names: Optional[Dict[int, str]] = None,
    min_conf_floor: float = MIN_OBJECT_CONF_FINAL,
    suppress_body_ids: Optional[Set[int]] = None,
) -> Tuple[List[dict], List[dict]]:
    """
    Parse person+keypoints from pose results and objects from detector results,
    mapping ROI-cropped object bboxes back to full-frame coordinates via `det_offset`.
    When `suppress_body_ids` is set (open-vocab mode), suppresses object boxes that
    heavily overlap a higher-confidence `hand` or `face` box (prevents bare-fist
    false positives).
    """
    persons = []
    kp_data = pose_r.keypoints.data if pose_r.keypoints is not None else None
    kp_cursor = 0
    if pose_r.boxes is not None:
        for box in pose_r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            bbox = np.array(box.xyxy[0].tolist(), dtype=np.float32)
            if cls == PERSON_CLS and conf >= PERSON_CONF:
                kps = (
                    kp_data[kp_cursor].cpu().numpy().astype(np.float32)
                    if kp_data is not None and kp_cursor < len(kp_data)
                    else np.zeros((NUM_KP, 3), dtype=np.float32)
                )
                persons.append({"bbox": _clamp_bbox(bbox, W, H), "kps": kps, "conf": conf})
            kp_cursor += 1

    persons.sort(key=lambda p: (p["bbox"][2] - p["bbox"][0]) * (p["bbox"][3] - p["bbox"][1]), reverse=True)

    skip = IGNORED_COCO_CLASSES if ignored_classes is None else ignored_classes
    ox_off, oy_off = float(det_offset[0]), float(det_offset[1])
    raw_objects = []
    body_part_boxes = []
    if det_r.boxes is not None:
        for box in det_r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            bbox = _clamp_bbox(np.array([x1 + ox_off, y1 + oy_off, x2 + ox_off, y2 + oy_off], dtype=np.float32), W, H)
            lbl = class_names.get(cls, str(cls)) if class_names else str(cls)
            if suppress_body_ids and cls in suppress_body_ids and lbl in ("hand", "face"):
                body_part_boxes.append({"bbox": bbox, "conf": conf, "label": lbl})
            if cls not in skip:
                raw_objects.append({"bbox": bbox, "conf": conf, "cls": cls, "label": lbl})

    if body_part_boxes and raw_objects:
        nose_pt = None
        if persons and float(persons[0]["kps"][0, 2]) > 0.35:
            nose_pt = (float(persons[0]["kps"][0, 0]), float(persons[0]["kps"][0, 1]))
        filtered_raw = []
        for o in raw_objects:
            # Suppress if a `hand`/`face` box explains the same region (e.g. bare hand at mouth/chin)
            ob = o["bbox"]
            o_area = max((ob[2] - ob[0]) * (ob[3] - ob[1]), 1.0)
            covers_nose = (
                nose_pt is not None
                and ob[0] <= nose_pt[0] <= ob[2]
                and ob[1] <= nose_pt[1] <= ob[3]
            )
            is_body_fp = False
            for bp in body_part_boxes:
                ix1 = max(ob[0], bp["bbox"][0]); iy1 = max(ob[1], bp["bbox"][1])
                ix2 = min(ob[2], bp["bbox"][2]); iy2 = min(ob[3], bp["bbox"][3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                contain = inter / o_area
                iou_bp = _iou(ob, bp["bbox"])
                if bp["conf"] > o["conf"] and (
                    iou_bp > 0.45
                    or (contain > 0.72 and bp["conf"] >= o["conf"] * 1.25)
                    or (contain > 0.45 and bp["conf"] >= o["conf"] * 2.0)
                ):
                    is_body_fp = True
                    break
                # Near-tie bare-hand hallucination (e.g. hand at face/chin with ~equal hand & object score)
                if o["conf"] < 0.40 and contain > 0.80 and bp["conf"] >= o["conf"] * 0.85:
                    is_body_fp = True
                    break
                if covers_nose and o["conf"] < 0.45 and contain > 0.65 and bp["conf"] >= o["conf"] * 0.70:
                    is_body_fp = True
                    break
            if not is_body_fp:
                filtered_raw.append(o)
        raw_objects = filtered_raw

    if not raw_objects or not persons:
        return persons, []

    px1, py1, px2, py2 = persons[0]["bbox"]
    person_area = max((px2 - px1) * (py2 - py1), 1.0)

    def obj_area(o):
        b = o["bbox"]
        return max((b[2] - b[0]) * (b[3] - b[1]), 1.0)

    objects = []
    for o in raw_objects:
        ratio = obj_area(o) / person_area
        if MIN_OBJ_PERSON_AREA_RATIO <= ratio <= MAX_OBJ_PERSON_AREA_RATIO:
            min_conf = min(min_conf_floor, 0.12) if ratio < 0.04 else min_conf_floor
            if o["conf"] >= min_conf:
                objects.append(o)

    if not objects:
        objects = [
            o for o in raw_objects
            if obj_area(o) / person_area >= MIN_OBJ_PERSON_AREA_RATIO * 0.5
            and o["conf"] >= max(0.05, min_conf_floor * 0.85)
        ]

    if not objects:
        return persons, []

    # IoU dedup
    objects.sort(key=lambda o: o["conf"], reverse=True)
    kept = []
    for o in objects:
        if not any(_iou(o["bbox"], k["bbox"]) > 0.55 for k in kept):
            kept.append(o)
    return persons, kept


def select_object_for_person(
    person: dict,
    objects: List[dict],
    preferred_obj_id: Optional[int] = None,
) -> Optional[dict]:
    """
    Choose the interacted object for a tracked person using BOTH wrists and
    extrapolated palm/hand centers (`estimate_hand_points`), with track hysteresis
    so tilted wrist angles never lose the held object.
    """
    if not objects:
        return None

    px1, py1, px2, py2 = person["bbox"]
    kps = person["kps"]
    person_w = max(px2 - px1, 1.0)
    max_wrist_dist = person_w * WRIST_SEARCH_RATIO
    anchors = [
        (float(kps[i][0]), float(kps[i][1]))
        for i in (9, 10) if float(kps[i][2]) > 0.10
    ]
    anchors.extend(estimate_hand_points(kps, conf_thresh=0.10).values())

    def wdist(obj):
        ocx = (obj["bbox"][0] + obj["bbox"][2]) / 2.0
        ocy = (obj["bbox"][1] + obj["bbox"][3]) / 2.0
        if anchors:
            return min(math.hypot(ocx - ax, ocy - ay) for ax, ay in anchors)
        return math.hypot(ocx - (px1 + px2) / 2.0, ocy - (py1 + py2) / 2.0)

    # Track hysteresis: keep following the same tracked object if it's still in range
    if preferred_obj_id is not None:
        for o in objects:
            if o.get("track_id") == preferred_obj_id and wdist(o) < max_wrist_dist * 1.6:
                return o

    if anchors:
        nearby = [o for o in objects if wdist(o) < max_wrist_dist]
        if nearby:
            return min(nearby, key=wdist)

    pcx = (px1 + px2) / 2.0
    pcy = (py1 + py2) / 2.0
    interior = [
        o for o in objects
        if px1 < (o["bbox"][0] + o["bbox"][2]) / 2.0 < px2
        and py1 < (o["bbox"][1] + o["bbox"][3]) / 2.0 < py2
    ]
    if interior:
        return min(
            interior,
            key=lambda o: math.hypot(
                (o["bbox"][0] + o["bbox"][2]) / 2.0 - pcx,
                (o["bbox"][1] + o["bbox"][3]) / 2.0 - pcy,
            ),
        )
    return None


def parse_yolo_pair(
    pose_r,
    det_r,
    H: int,
    W: int,
    det_offset: Tuple[int, int] = (0, 0),
) -> Tuple[List[dict], Optional[np.ndarray]]:
    """Backward-compatible helper returning `(persons, best_obj_bbox)`."""
    persons, objects = parse_yolo_detections(pose_r, det_r, H, W, det_offset=det_offset)
    if not persons or not objects:
        return persons, None
    best = select_object_for_person(persons[0], objects)
    return persons, (best["bbox"] if best is not None else None)


# ══════════════════════════════════════════════════════════════
# Person-centered, scale-invariant sequence feature encoder
# ══════════════════════════════════════════════════════════════
def _torso_frame(pbox: np.ndarray, kps: np.ndarray) -> Tuple[float, float, float]:
    """
    Compute translation- & scale-invariant anchor (cx, cy, scale) from a person.
    Anchor = midpoint of hips (11,12), falling back to shoulders (5,6), then pbox center.
    Scale  = torso length (shoulder-mid to hip-mid), falling back to 0.4 * person_h.
    """
    px1, py1, px2, py2 = pbox
    ph = max(float(py2 - py1), 1.0)
    pw = max(float(px2 - px1), 1.0)

    sh_vis = [kps[i, :2] for i in (5, 6) if kps[i, 2] > 0.20]
    hp_vis = [kps[i, :2] for i in (11, 12) if kps[i, 2] > 0.20]

    sh_mid = np.mean(sh_vis, axis=0) if sh_vis else None
    hp_mid = np.mean(hp_vis, axis=0) if hp_vis else None

    if hp_mid is not None:
        cx, cy = float(hp_mid[0]), float(hp_mid[1])
    elif sh_mid is not None:
        cx, cy = float(sh_mid[0]), float(sh_mid[1])
    else:
        cx, cy = (px1 + px2) / 2.0, (py1 + py2) / 2.0

    if sh_mid is not None and hp_mid is not None:
        torso = float(np.linalg.norm(sh_mid - hp_mid))
        scale = max(torso, 0.15 * ph, 10.0)
    else:
        scale = max(0.40 * ph, 0.50 * pw, 10.0)

    return cx, cy, scale


def encode_frame_invariant(
    pbox: np.ndarray,
    kps: np.ndarray,
    obj_bbox: Optional[np.ndarray],
    prev_state: Optional[dict] = None,
    hand_state: Optional[np.ndarray] = None,
    visual_roi: Optional[np.ndarray] = None,
    kalman_obj_vel: Optional[Tuple[float, float]] = None,
) -> Tuple[np.ndarray, dict]:
    """
    Encode a single frame into a 125-dim multi-modal invariant vector:
      - [0..51]:   Person-centered, torso-scaled 17 keypoints (51d)
      - [51..67]:  Object-person & extrapolated palm/hand spatial geometry (16d)
      - [67..81]:  Real 2D kinematics + catch/hold coupling & deceleration (14d)
      - [81..89]:  Hand articulation, pinch, & 100DOH-style contact state (8d)
      - [89..93]:  3D camera-axis (Z) foreshortening & scale-closing cues (4d)
      - [93..125]: Backbone P3 `RoIAlign` / streaming video visual token (32d)
    """
    cx, cy, scale = _torso_frame(pbox, kps)

    # 1) Person-centered, torso-scaled keypoints (17 * 3 = 51 dims)
    pose = np.zeros((NUM_KP, 3), dtype=np.float32)
    valid_kp = kps[:, 2] > 0.10
    pose[valid_kp, 0] = np.clip((kps[valid_kp, 0] - cx) / scale, -4.0, 4.0)
    pose[valid_kp, 1] = np.clip((kps[valid_kp, 1] - cy) / scale, -4.0, 4.0)
    pose[valid_kp, 2] = np.clip(kps[valid_kp, 2], 0.0, 1.0)
    pose_flat = pose.reshape(-1)  # 51

    # 2) Object-person invariant geometry (16 dims)
    obj_visible = 1.0 if obj_bbox is not None else 0.0
    obj_rel_center = np.zeros(2, dtype=np.float32)
    obj_rel_size = np.zeros(2, dtype=np.float32)
    l_w2o = np.zeros(3, dtype=np.float32)
    l_in_obj = 0.0
    r_w2o = np.zeros(3, dtype=np.float32)
    r_in_obj = 0.0
    min_w2o_dist = 4.0
    obj_above_sh = 0.0
    hands = estimate_hand_points(kps, conf_thresh=0.15)

    ocx_norm = ocy_norm = None
    if obj_bbox is not None:
        ox1, oy1, ox2, oy2 = obj_bbox
        ocx = (ox1 + ox2) / 2.0
        ocy = (oy1 + oy2) / 2.0
        ow = max(ox2 - ox1, 1.0)
        oh = max(oy2 - oy1, 1.0)
        ocx_norm = float(np.clip((ocx - cx) / scale, -4.0, 4.0))
        ocy_norm = float(np.clip((ocy - cy) / scale, -4.0, 4.0))
        obj_rel_center[:] = (ocx_norm, ocy_norm)
        obj_rel_size[:] = (
            float(np.clip(ow / scale, 0.0, 3.0)),
            float(np.clip(oh / scale, 0.0, 3.0)),
        )

        pad_x, pad_y = ow * 0.25, oh * 0.25
        dists = []
        for idx, vec_out in ((9, l_w2o), (10, r_w2o)):
            if kps[idx, 2] > 0.15:
                wx, wy = float(kps[idx, 0]), float(kps[idx, 1])
                hx, hy = hands.get(idx, (wx, wy))
                dw = math.hypot(ocx - wx, ocy - wy)
                dh = math.hypot(ocx - hx, ocy - hy)
                ax, ay = (hx, hy) if dh < dw else (wx, wy)
                dx = float(np.clip((ocx - ax) / scale, -4.0, 4.0))
                dy = float(np.clip((ocy - ay) / scale, -4.0, 4.0))
                d = min(4.0, math.hypot(dx, dy))
                vec_out[:] = (dx, dy, d)
                dists.append(d)
                in_box = 1.0 if (
                    (ox1 - pad_x <= wx <= ox2 + pad_x and oy1 - pad_y <= wy <= oy2 + pad_y)
                    or (ox1 - pad_x <= hx <= ox2 + pad_x and oy1 - pad_y <= hy <= oy2 + pad_y)
                ) else 0.0
                if idx == 9:
                    l_in_obj = in_box
                else:
                    r_in_obj = in_box
        if dists:
            min_w2o_dist = min(dists)

        for sh_i in (5, 6):
            if kps[sh_i, 2] > 0.20:
                obj_above_sh = max(obj_above_sh, float(np.clip((kps[sh_i, 1] - ocy) / scale, -2.0, 2.0)))

    elbow_ext = 0.0
    for sh_i, el_i, wr_i in ((5, 7, 9), (6, 8, 10)):
        if kps[sh_i, 2] > 0.20 and kps[el_i, 2] > 0.20 and kps[wr_i, 2] > 0.20:
            ba = kps[sh_i, :2] - kps[el_i, :2]
            bc = kps[wr_i, :2] - kps[el_i, :2]
            cos = float(np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8))
            ang = math.degrees(math.acos(float(np.clip(cos, -1.0, 1.0))))
            elbow_ext = max(elbow_ext, max(0.0, (ang - 90.0) / 90.0))

    wrist_above_sh = 0.0
    for wr_i, sh_i in ((9, 5), (10, 6)):
        if kps[wr_i, 2] > 0.20 and kps[sh_i, 2] > 0.20:
            wrist_above_sh = max(
                wrist_above_sh,
                float(np.clip((kps[sh_i, 1] - kps[wr_i, 1]) / scale, -2.0, 2.0)),
            )

    spatial = np.array([
        obj_visible,
        obj_rel_center[0], obj_rel_center[1],
        obj_rel_size[0], obj_rel_size[1],
        l_w2o[0], l_w2o[1], l_w2o[2], l_in_obj,
        r_w2o[0], r_w2o[1], r_w2o[2], r_in_obj,
        min_w2o_dist,
        elbow_ext,
        wrist_above_sh,
    ], dtype=np.float32)  # 16

    # 3) Real 2D kinematics (blending Kalman-smoothed object velocity when available)
    l_vel = np.zeros(2, dtype=np.float32)
    r_vel = np.zeros(2, dtype=np.float32)
    obj_vel = np.zeros(2, dtype=np.float32)
    d_min_dist = 0.0

    lw_pos = pose[9, :2].copy() if kps[9, 2] > 0.15 else None
    rw_pos = pose[10, :2].copy() if kps[10, 2] > 0.15 else None
    o_pos = np.array([ocx_norm, ocy_norm], dtype=np.float32) if ocx_norm is not None else None

    if prev_state is not None:
        if lw_pos is not None and prev_state["lw"] is not None:
            l_vel = np.clip(lw_pos - prev_state["lw"], -2.0, 2.0)
        if rw_pos is not None and prev_state["rw"] is not None:
            r_vel = np.clip(rw_pos - prev_state["rw"], -2.0, 2.0)
        if o_pos is not None and prev_state["obj"] is not None:
            raw_ov = o_pos - prev_state["obj"]
            if kalman_obj_vel is not None:
                kv = np.array([kalman_obj_vel[0] / scale, kalman_obj_vel[1] / scale], dtype=np.float32)
                raw_ov = 0.5 * raw_ov + 0.5 * kv
            obj_vel = np.clip(raw_ov, -2.0, 2.0)
        if obj_visible > 0.5 and prev_state["obj_vis"] > 0.5:
            d_min_dist = float(np.clip(min_w2o_dist - prev_state["min_dist"], -2.0, 2.0))

    l_speed = float(np.linalg.norm(l_vel))
    r_speed = float(np.linalg.norm(r_vel))
    if l_speed >= r_speed:
        max_w_speed = l_speed
        upward = float(-l_vel[1])
    else:
        max_w_speed = r_speed
        upward = float(-r_vel[1])
    obj_speed = float(np.linalg.norm(obj_vel))

    rel_obj_wrist_speed = 0.0
    closing_speed = 0.0
    obj_accel = 0.0
    if obj_visible > 0.5 and o_pos is not None:
        best_w_pos = None
        best_w_vel = None
        best_d = 1e9
        if lw_pos is not None:
            dl = float(np.linalg.norm(o_pos - lw_pos))
            best_d, best_w_pos, best_w_vel = dl, lw_pos, l_vel
        if rw_pos is not None:
            dr = float(np.linalg.norm(o_pos - rw_pos))
            if dr < best_d:
                best_d, best_w_pos, best_w_vel = dr, rw_pos, r_vel
        if best_w_pos is not None and prev_state is not None and prev_state["obj_vis"] > 0.5:
            rel_v = obj_vel - best_w_vel
            rel_obj_wrist_speed = float(np.clip(np.linalg.norm(rel_v), 0.0, 3.0))
            to_obj = o_pos - best_w_pos
            norm_to_obj = float(np.linalg.norm(to_obj)) + 1e-6
            closing_speed = float(np.clip(-np.dot(rel_v, to_obj / norm_to_obj), -3.0, 3.0))
        if prev_state is not None and prev_state["obj_vis"] > 0.5:
            obj_accel = float(np.clip(obj_speed - prev_state.get("obj_speed", 0.0), -2.0, 2.0))

    kinematics = np.array([
        l_vel[0], l_vel[1],
        r_vel[0], r_vel[1],
        max_w_speed,
        upward,
        obj_vel[0], obj_vel[1],
        obj_speed,
        d_min_dist,
        obj_above_sh,
        rel_obj_wrist_speed,
        closing_speed,
        obj_accel,
    ], dtype=np.float32)  # 14

    # 4) Hand articulation & contact state (8 dims)
    if hand_state is not None and len(hand_state) == HAND_STATE_DIM:
        hs_vec = hand_state.astype(np.float32)
    else:
        # Synthesize geometric contact fallback when raw image isn't supplied (e.g. augmented cache)
        lc = float(np.clip(max(l_in_obj, 1.0 - l_w2o[2] / 0.85) if obj_visible > 0.5 and kps[9, 2] > 0.15 else 0.0, 0.0, 1.0))
        rc = float(np.clip(max(r_in_obj, 1.0 - r_w2o[2] / 0.85) if obj_visible > 0.5 and kps[10, 2] > 0.15 else 0.0, 0.0, 1.0))
        hs_vec = np.array([lc * 0.6, rc * 0.6, lc * 0.5, rc * 0.5, lc, rc, max(lc, rc) * 0.5, wrist_above_sh * 0.5], dtype=np.float32)

    # 5) 3D camera-axis (Z) foreshortening & scale-closing velocity (4 dims)
    prev_oscale = prev_state.get("obj_app_scale") if prev_state is not None else None
    depth3d_vec, obj_app_scale = Depth3DEstimator.compute(kps, hands, obj_bbox, scale, prev_oscale)

    # 6) Backbone RoIAlign / streaming video visual token (32 dims)
    if visual_roi is not None and len(visual_roi) == VISUAL_ROI_DIM:
        vis_vec = visual_roi.astype(np.float32)
    else:
        vis_vec = np.zeros(VISUAL_ROI_DIM, dtype=np.float32)

    feat = np.concatenate([pose_flat, spatial, kinematics, hs_vec, depth3d_vec, vis_vec], axis=0)  # 125
    state = {
        "lw": lw_pos,
        "rw": rw_pos,
        "obj": o_pos,
        "obj_vis": obj_visible,
        "min_dist": min_w2o_dist,
        "obj_speed": obj_speed,
        "obj_app_scale": obj_app_scale,
    }
    return feat, state


def encode_sequence_invariant(
    pboxes: np.ndarray,
    kps_seq: np.ndarray,
    obj_bboxes: np.ndarray,
    obj_valid: np.ndarray,
    hand_seq: Optional[np.ndarray] = None,
    vis_seq: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Encode a T-frame trajectory into (T, FEAT_DIM=125) multi-modal features."""
    T = len(pboxes)
    feats = np.zeros((T, FEAT_DIM), dtype=np.float32)
    prev = None
    for t in range(T):
        ob = obj_bboxes[t] if obj_valid[t] > 0.5 else None
        hs = hand_seq[t] if (hand_seq is not None and obj_valid[t] > 0.5) else (
            hand_seq[t] * np.array([1, 1, 1, 1, 0, 0, 0, 1], dtype=np.float32) if hand_seq is not None else None
        )
        vs = vis_seq[t] if (vis_seq is not None and obj_valid[t] > 0.5) else None
        feats[t], prev = encode_frame_invariant(pboxes[t], kps_seq[t], ob, prev, hand_state=hs, visual_roi=vs)
    return feats


# ══════════════════════════════════════════════════════════════
# Lightweight Temporal HOI Head (~30K params)
# ══════════════════════════════════════════════════════════════
class DepthwiseTemporalBlock(nn.Module):
    """
    Strictly causal residual depthwise-separable dilated 1D conv block.
    Uses left-only padding (`(kernel_size - 1) * dilation`) and per-timestep
    LayerNorm (never normalizing across future timesteps) so timestep `t`
    depends strictly on `<= t` for immediate online reaction at `t = T - 1`.
    """
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.30):
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.dw = nn.Conv1d(
            channels, channels, kernel_size=kernel_size,
            padding=0, dilation=dilation, groups=channels,
        )
        self.pw = nn.Conv1d(channels, channels, kernel_size=1)
        self.norm = nn.LayerNorm(channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        h = F.pad(x, (self.left_pad, 0))
        h = self.dw(h)
        h = self.pw(h)
        h = self.norm(h.transpose(1, 2)).transpose(1, 2)
        h = self.act(h)
        h = self.drop(h)
        return x + h


class HOIHead(nn.Module):
    """
    Lightweight Causal Multi-Scale Depthwise 1D-TCN with Recency Pooling
    (`h[:, -1]` + Temporal Attention + Max Pooling) and Multiple Instance
    Learning (MIL) bag pooling support (~32K params).
    """
    arch_name = "tcn"

    def __init__(
        self,
        in_dim: int = FEAT_DIM,
        d_model: int = D_MODEL,
        num_classes: int = NUM_HOI,
        dropout: float = 0.35,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.d_model = d_model

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.85),
        )
        self.tcn = nn.Sequential(
            DepthwiseTemporalBlock(d_model, kernel_size=3, dilation=1, dropout=dropout),
            DepthwiseTemporalBlock(d_model, kernel_size=3, dilation=2, dropout=dropout),
            DepthwiseTemporalBlock(d_model, kernel_size=3, dilation=4, dropout=dropout),
        )
        self.attn_pool = nn.Linear(d_model, 1)
        self.bag_attn = nn.Linear(d_model * 3, 1)
        self.classifier = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def _encode_window(self, seq_feat: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(seq_feat)                           # (B, T, C)
        h = self.tcn(h.transpose(1, 2)).transpose(1, 2)      # (B, T, C)
        attn_w = F.softmax(self.attn_pool(h), dim=1)         # (B, T, 1)
        pooled_attn = (h * attn_w).sum(dim=1)                # (B, C)
        pooled_last = h[:, -1, :]                            # (B, C) immediate recency cue
        pooled_max = h.max(dim=1).values                     # (B, C)
        return torch.cat([pooled_attn, pooled_last, pooled_max], dim=1)  # (B, 3C)

    def forward(self, seq_feat: torch.Tensor) -> torch.Tensor:
        if seq_feat.dim() == 4:
            B, K, T, F_dim = seq_feat.shape
            emb = self._encode_window(seq_feat.reshape(B * K, T, F_dim))
            emb = emb.reshape(B, K, -1)
            bag_w = F.softmax(self.bag_attn(emb), dim=1)
            bag_attn = (emb * bag_w).sum(dim=1)
            bag_max = emb.max(dim=1).values
            fused = 0.5 * (bag_attn + bag_max)
            return self.classifier(fused)

        if seq_feat.dim() == 2:
            seq_feat = seq_feat.unsqueeze(1)
        fused = self._encode_window(seq_feat)
        return self.classifier(fused)


class HybridHOIHead(nn.Module):
    """
    4-Stream Cross-Modal + Dual-Path (Causal TCN + GRU) HOI Action Head:
      1. Pose Stream (51d)
      2. Interaction-Geometry Stream (16d)
      3. Kinematics + Hand-Contact + 3D Depth Stream (26d when in_dim=125, else 14d)
      4. Backbone `RoIAlign` / Streaming Video Visual Stream (32d when in_dim=125)
    Supports both full 125-dim multi-modal features and legacy 81-dim checkpoints.
    """
    arch_name = "hybrid"

    def __init__(
        self,
        in_dim: int = FEAT_DIM,
        d_model: int = D_MODEL,
        num_classes: int = NUM_HOI,
        dropout: float = 0.35,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.d_model = d_model
        self.pose_dim = NUM_KP * 3       # 51
        self.inter_dim = 16              # 16
        self.has_visual = (in_dim >= BASE_FEAT_DIM + HAND_STATE_DIM + DEPTH_3D_DIM + VISUAL_ROI_DIM)
        self.vis_dim = VISUAL_ROI_DIM if self.has_visual else 0
        self.kin_dim = max(1, in_dim - self.pose_dim - self.inter_dim - self.vis_dim)
        stream_dim = 48
        n_streams = 4 if self.has_visual else 3

        self.pose_enc = nn.Sequential(
            nn.Linear(self.pose_dim, stream_dim),
            nn.LayerNorm(stream_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
        )
        self.inter_enc = nn.Sequential(
            nn.Linear(self.inter_dim, stream_dim),
            nn.LayerNorm(stream_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
        )
        self.kin_enc = nn.Sequential(
            nn.Linear(self.kin_dim, stream_dim),
            nn.LayerNorm(stream_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
        )
        self.vis_enc = (
            nn.Sequential(
                nn.Linear(self.vis_dim, stream_dim),
                nn.LayerNorm(stream_dim),
                nn.GELU(),
                nn.Dropout(dropout * 0.7),
            )
            if self.has_visual else None
        )

        self.modality_gate = nn.Sequential(
            nn.Linear(stream_dim * n_streams, n_streams),
            nn.Sigmoid(),
        )
        self.fuse_proj = nn.Sequential(
            nn.Linear(stream_dim * n_streams, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.8),
        )
        self.tcn = nn.Sequential(
            DepthwiseTemporalBlock(d_model, kernel_size=3, dilation=1, dropout=dropout),
            DepthwiseTemporalBlock(d_model, kernel_size=3, dilation=2, dropout=dropout),
            DepthwiseTemporalBlock(d_model, kernel_size=3, dilation=4, dropout=dropout),
        )
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=1,
            batch_first=True,
        )
        self.temporal_norm = nn.LayerNorm(d_model)
        self.attn_pool = nn.Linear(d_model, 1)
        self.bag_attn = nn.Linear(d_model * 3, 1)
        self.classifier = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def _encode_window(self, seq_feat: torch.Tensor) -> torch.Tensor:
        c0 = self.pose_dim
        c1 = c0 + self.inter_dim
        c2 = c1 + self.kin_dim
        s_pose = self.pose_enc(seq_feat[..., :c0])
        s_inter = self.inter_enc(seq_feat[..., c0:c1])
        s_kin = self.kin_enc(seq_feat[..., c1:c2])

        if self.has_visual and self.vis_enc is not None:
            s_vis = self.vis_enc(seq_feat[..., c2:c2 + self.vis_dim])
            streams = [s_pose, s_inter, s_kin, s_vis]
        else:
            streams = [s_pose, s_inter, s_kin]

        cat_streams = torch.cat(streams, dim=-1)
        gates = self.modality_gate(cat_streams)
        gated = torch.cat([s * gates[..., i:i + 1] for i, s in enumerate(streams)], dim=-1)

        x = self.fuse_proj(gated)
        h_tcn = self.tcn(x.transpose(1, 2)).transpose(1, 2)
        h_gru, _ = self.gru(x)
        h = self.temporal_norm(h_tcn + h_gru)

        attn_w = F.softmax(self.attn_pool(h), dim=1)
        pooled_attn = (h * attn_w).sum(dim=1)
        pooled_last = h[:, -1, :]
        pooled_max = h.max(dim=1).values
        return torch.cat([pooled_attn, pooled_last, pooled_max], dim=1)

    def forward(self, seq_feat: torch.Tensor) -> torch.Tensor:
        if seq_feat.dim() == 4:
            B, K, T, F_dim = seq_feat.shape
            emb = self._encode_window(seq_feat.reshape(B * K, T, F_dim))
            emb = emb.reshape(B, K, -1)
            bag_w = F.softmax(self.bag_attn(emb), dim=1)
            bag_attn = (emb * bag_w).sum(dim=1)
            bag_max = emb.max(dim=1).values
            fused = 0.5 * (bag_attn + bag_max)
            return self.classifier(fused)

        if seq_feat.dim() == 2:
            seq_feat = seq_feat.unsqueeze(1)
        fused = self._encode_window(seq_feat)
        return self.classifier(fused)


def build_hoi_head(
    arch: str = "hybrid",
    in_dim: int = FEAT_DIM,
    d_model: int = D_MODEL,
    num_classes: int = NUM_HOI,
    dropout: float = 0.35,
) -> nn.Module:
    key = (arch or "hybrid").lower()
    if key == "tcn":
        return HOIHead(in_dim=in_dim, d_model=d_model, num_classes=num_classes, dropout=dropout)
    if key == "hybrid":
        return HybridHOIHead(in_dim=in_dim, d_model=d_model, num_classes=num_classes, dropout=dropout)
    if key == "query_hoi":
        return QueryHOITransformer(in_dim=in_dim, d_model=d_model, num_classes=num_classes, dropout=dropout)
    raise ValueError(f"Unknown HOI head architecture '{arch}'. Choose 'hybrid', 'query_hoi', or 'tcn'.")


# ══════════════════════════════════════════════════════════════
# Unified 1-Pass HOI Network (synced with hoi_pipeline.py & test_hoi.py)
# ══════════════════════════════════════════════════════════════
class LatestFrameCamera:
    """
    Background camera reader that continuously drains OpenCV's capture buffer
    and keeps only the most recent frame, eliminating multi-frame queue lag.
    """
    def __init__(self, camera_idx: int = 0, width: int = 640, height: int = 480, fps: int = 30):
        self.cap = cv2.VideoCapture(camera_idx)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {camera_idx}. Try changing the device index.")
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)

        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._ok: bool = False
        self._stopped: bool = False
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self):
        while not self._stopped:
            ok, frame = self.cap.read()
            with self._lock:
                self._ok = ok
                if ok and frame is not None:
                    self._frame = frame
            if not ok:
                break

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        with self._lock:
            if not self._ok or self._frame is None:
                return False, None
            return True, self._frame.copy()

    def release(self):
        self._stopped = True
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self.cap.release()


class OnePassHOINet(nn.Module):
    """
    Unified inference & training module:
      - Pluggable `PerceptionBackend` (default: `UltralyticsDualBackend`, running
        pose + tight wrist-ROI object detection in parallel at `imgsz=320`).
      - Person & object tracking (`BoxTracker`) with per-person rolling
        temporal buffers and track-hysteresis object association.
      - Lightweight Causal 1D-TCN `HOIHead` with recency pooling (`h[:, -1]`)
        over `SEQ_LEN=10` frames + asymmetric fast-rise / slow-fall smoothing
        and recent-object presence gating.
    """
    def __init__(
        self,
        backend:          Optional[PerceptionBackend] = None,
        backend_name:     str = "ultralytics",
        yolo_pose_path:   str = "yolov8n-pose.pt",
        yolo_det_path:    str = "yolov8n.pt",
        det_prompts:      Optional[List[str]] = None,
        imgsz:            int = YOLO_IMGSZ,
        seq_len:          int = SEQ_LEN,
        d_model:          int = D_MODEL,
        hoi_arch:         str = "hybrid",
        smooth_alpha:     float = 0.50,
        roi_crop:         bool = True,
        use_video_stream: bool = False,
        parallel:         "bool | str" = "auto",
        device:           Optional[str] = None,
    ):
        super().__init__()
        self.backend_name = backend_name
        self.yolo_pose_path = yolo_pose_path
        self.yolo_det_path = yolo_det_path
        self.det_prompts = list(det_prompts) if det_prompts else None
        self.imgsz = imgsz
        self.seq_len = seq_len
        self.d_model = d_model
        self.hoi_arch = hoi_arch
        self.smooth_alpha = smooth_alpha
        self.roi_crop = roi_crop
        self.use_video_stream = use_video_stream
        self.parallel_pref = parallel
        self.device_str = device or (
            "mps" if torch.backends.mps.is_available() else
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.head = build_hoi_head(arch=hoi_arch, in_dim=FEAT_DIM, d_model=d_model, num_classes=NUM_HOI)
        self.pairwise_scorer = PairwiseInteractionScorer()
        self.smoother = TemporalSmoother(alpha=smooth_alpha)
        self.checkpoint_path: Optional[str] = None

        self._backend: Optional[PerceptionBackend] = backend
        self._owns_backend: bool = (backend is None)
        self._person_tracker = KalmanBoxTracker(iou_thresh=0.22, max_dist_ratio=1.6, max_age=10)
        self._obj_tracker = KalmanBoxTracker(iou_thresh=0.12, max_dist_ratio=2.5, max_age=8)
        self._hand_analyzer = HandStateAnalyzer(use_mediapipe=True)
        self._video_branch: Optional[StreamingVideoBranch] = (
            StreamingVideoBranch(
                out_dim=VISUAL_ROI_DIM,
                pretrained=True,
                async_mode=True,
                device=self.device_str,
            )
            if use_video_stream else None
        )
        # Preallocated reusable inference sequence buffers (zero per-frame alloc)
        self._seq_np_buf: Optional[np.ndarray] = None
        self._seq_cpu_buf: Optional[torch.Tensor] = None
        self._seq_dev_buf: Optional[torch.Tensor] = None
        self._vis_zero_buf = np.zeros(VISUAL_ROI_DIM, dtype=np.float32)
        self._hand_box_buf = np.empty(4, dtype=np.float32)
        self._track_states: Dict[int, dict] = {}
        self._primary_person_id: Optional[int] = None
        self._last_roi_person: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._roi_miss_count = 0
        self._last_latency_ms = 0.0
        self._last_obj_label: Optional[str] = None
        self._last_obj_vis_ratio = 0.0
        self._fidx = 0

    def switch_backend(
        self,
        pose_model: Optional[str] = None,
        det_model: Optional[str] = None,
        det_prompts: Optional[List[str]] = None,
        imgsz: Optional[int] = None,
        backend_name: Optional[str] = None,
    ):
        """Hot-swap the perception backend live (used by interactive UI buttons)."""
        self.close()
        if pose_model is not None:
            self.yolo_pose_path = pose_model
        if det_model is not None:
            self.yolo_det_path = det_model
        self.det_prompts = list(det_prompts) if det_prompts else None
        if imgsz is not None:
            self.imgsz = imgsz
        if backend_name is not None:
            self.backend_name = backend_name
        self._backend = None
        self._owns_backend = True
        self.reset_temporal_state()
        self._ensure_perception()

    def model_info(self) -> dict:
        """Return live telemetry & active model metadata for the UI info panel."""
        params = sum(p.numel() for p in self.head.parameters())
        bname = self._backend.name if self._backend is not None else (
            f"{self.backend_name}({Path(self.yolo_pose_path).stem}+{Path(self.yolo_det_path).stem})"
        )
        return {
            "backend": bname,
            "backend_name": self.backend_name,
            "pose_model": Path(self.yolo_pose_path).name,
            "det_model": Path(self.yolo_det_path).name,
            "prompts": self.det_prompts,
            "hoi_arch": getattr(self.head, "arch_name", self.hoi_arch),
            "hoi_params": params,
            "seq_len": self.seq_len,
            "feat_dim": self.head.in_dim,
            "imgsz": self.imgsz,
            "roi_crop": self.roi_crop,
            "video_stream": self.use_video_stream,
            "parallel_mode": getattr(self._backend, "parallel_mode", "single_pass"),
            "device": self.device_str,
            "checkpoint": Path(self.checkpoint_path).name if self.checkpoint_path else "untrained",
            "latency_ms": self._last_latency_ms,
            "obj_vis_ratio": self._last_obj_vis_ratio,
            "obj_label": self._last_obj_label,
        }

    def benchmark_imgsz(
        self,
        candidates: Tuple[int, ...] = (192, 256, 320, 416),
        target_fps: float = 25.0,
        sample_frame: Optional[np.ndarray] = None,
    ) -> Tuple[int, List[dict]]:
        """Benchmark candidate `imgsz` values and configure this net to the best one."""
        self._ensure_perception()
        best_sz, results = benchmark_perception_imgsz(
            self._backend,
            candidates=candidates,
            target_fps=target_fps,
            sample_frame=sample_frame,
        )
        self.imgsz = best_sz
        return best_sz, results

    def _ensure_seq_buffers(self, head_device: torch.device) -> Tuple[np.ndarray, torch.Tensor, torch.Tensor]:
        in_dim = int(self.head.in_dim)
        if (
            self._seq_np_buf is None
            or self._seq_np_buf.shape != (self.seq_len, in_dim)
            or self._seq_dev_buf is None
            or self._seq_dev_buf.device != head_device
        ):
            self._seq_np_buf = np.empty((self.seq_len, in_dim), dtype=np.float32)
            self._seq_cpu_buf = torch.from_numpy(self._seq_np_buf).unsqueeze(0)
            if head_device.type == "cpu":
                self._seq_dev_buf = self._seq_cpu_buf
            else:
                self._seq_dev_buf = torch.empty((1, self.seq_len, in_dim), dtype=torch.float32, device=head_device)
        return self._seq_np_buf, self._seq_cpu_buf, self._seq_dev_buf

    def close(self):
        self._hand_analyzer.close()
        if self._video_branch is not None:
            self._video_branch.close()
        if self._backend is not None and self._owns_backend:
            self._backend.close()

    def _ensure_perception(self):
        if self._backend is None:
            self._backend = create_perception_backend(
                backend_name=self.backend_name,
                pose_model=self.yolo_pose_path,
                det_model=self.yolo_det_path,
                det_prompts=self.det_prompts,
                imgsz=self.imgsz,
                device=self.device_str,
                parallel=self.parallel_pref,
            )
            self._owns_backend = True
        if hasattr(self._backend, "ensure_loaded"):
            self._backend.ensure_loaded()

    def reset_temporal_state(self):
        self._person_tracker.reset()
        self._obj_tracker.reset()
        if self._video_branch is not None:
            self._video_branch.reset_state()
        self._track_states.clear()
        self._primary_person_id = None
        self._last_roi_person = None
        self._roi_miss_count = 0
        self.smoother.reset()
        self._fidx = 0

    def _get_person_state(self, pid: int) -> dict:
        if pid not in self._track_states:
            self._track_states[pid] = {
                "feat_buf": deque(maxlen=self.seq_len),
                "prev_state": None,
                "smoother": TemporalSmoother(alpha=self.smooth_alpha),
                "coaster": HandObjectCoaster(max_coast=MAX_HAND_COAST),
                "last_obj_id": None,
                "frames_since_obj": 999,
                "last_seen": self._fidx,
            }
        st = self._track_states[pid]
        st["last_seen"] = self._fidx
        return st

    def forward(self, seq_feat: torch.Tensor) -> torch.Tensor:
        return self.head(seq_feat)

    @torch.no_grad()
    def predict(self, frame_bgr: np.ndarray, debug: bool = False) -> HOIResult:
        """
        Single-call frame-to-HOI prediction via the configured `PerceptionBackend`.
        """
        import time as _time
        t0 = _time.monotonic()
        self._ensure_perception()
        self.head.eval()
        self._fidx += 1
        H, W = frame_bgr.shape[:2]

        # Build tight wrist ROI from previous tracked person so pose & det run in parallel
        roi_tuple = None
        if self.roi_crop and self._last_roi_person is not None:
            roi_tuple = compute_person_wrist_roi(
                self._last_roi_person[0], self._last_roi_person[1], W, H
            )

        det_out = self._backend.detect(
            frame_bgr,
            roi_bbox=roi_tuple,
            debug=(debug and self._fidx % 10 == 0),
        )
        roi_bbox = det_out.roi_bbox
        persons = self._person_tracker.update(det_out.persons)
        objects = self._obj_tracker.update(det_out.objects)

        if not persons:
            self._roi_miss_count += 1
            if self._roi_miss_count >= 5:
                self._last_roi_person = None
            self._last_obj_label = None
            self._last_obj_vis_ratio = 0.0
            self._last_latency_ms = (_time.monotonic() - t0) * 1000.0
            empty = {c: (1.0 if c == "no_interaction" else 0.0) for c in HOI_CLASSES}
            sm = self.smoother.update(empty)
            return HOIResult(
                hoi_class="no_interaction", confidence=round(sm["no_interaction"], 3),
                scores=sm, person_bbox=None, ball_bbox=None,
                keypoints=None, frame_idx=self._fidx, roi_bbox=roi_bbox,
                latency_ms=self._last_latency_ms,
            )

        # Keep following the primary tracked person if still present, else largest
        person = None
        if self._primary_person_id is not None:
            for p in persons:
                if p.get("track_id") == self._primary_person_id:
                    person = p
                    break
        if person is None:
            person = persons[0]
            self._primary_person_id = person.get("track_id")

        pid = int(person.get("track_id", 1))
        pbox = person["bbox"]
        kps = person["kps"]
        self._last_roi_person = (pbox.copy(), kps.copy())
        self._roi_miss_count = 0

        st = self._get_person_state(pid)
        hands = estimate_hand_points(kps, conf_thresh=0.12)
        chosen_obj = self.pairwise_scorer.select_best(
            person, objects, hands,
            preferred_obj_id=st["last_obj_id"],
            max_dist_ratio=WRIST_SEARCH_RATIO,
        )
        # Bridge momentary detector dropouts during wrist tilts using NCC template matching
        chosen_obj = st["coaster"].update(frame_bgr, kps, pbox, chosen_obj)
        obj_bbox = chosen_obj["bbox"] if chosen_obj is not None else None
        kalman_ov = chosen_obj.get("kalman_vel") if chosen_obj is not None else None
        oid = int(chosen_obj["track_id"]) if (chosen_obj is not None and chosen_obj.get("track_id") is not None) else None
        olbl = chosen_obj.get("label") if chosen_obj is not None else None
        self._last_obj_label = olbl
        if obj_bbox is not None:
            if oid is not None:
                st["last_obj_id"] = oid
            st["frames_since_obj"] = 0
        else:
            st["frames_since_obj"] += 1

        # Extract hand articulation/contact + backbone RoIAlign / streaming video tokens
        _, _, t_scale = _torso_frame(pbox, kps)
        hand_vec = self._hand_analyzer.analyze(frame_bgr, kps, hands, obj_bbox, t_scale)

        dom_hand_box = None
        if hands:
            # Pick hand closer to object (or higher hand if no object)
            if obj_bbox is not None:
                ocx, ocy = (obj_bbox[0] + obj_bbox[2]) * 0.5, (obj_bbox[1] + obj_bbox[3]) * 0.5
                hx, hy = min(hands.values(), key=lambda pt: math.hypot(pt[0] - ocx, pt[1] - ocy))
            else:
                hx, hy = min(hands.values(), key=lambda pt: pt[1])
            hr = max(20.0, 0.35 * t_scale)
            self._hand_box_buf[0] = max(0.0, hx - hr)
            self._hand_box_buf[1] = max(0.0, hy - hr)
            self._hand_box_buf[2] = min(float(W), hx + hr)
            self._hand_box_buf[3] = min(float(H), hy + hr)
            dom_hand_box = self._hand_box_buf

        if det_out.visual_pooler is not None:
            vis_vec = det_out.visual_pooler.pool_visual_token(dom_hand_box, obj_bbox, W, H)
        else:
            vis_vec = self._vis_zero_buf
        if self._video_branch is not None:
            # Non-blocking async submit + instant O(1) read of latest TSM token
            vid_vec = self._video_branch.extract_crop_token(
                frame_bgr, roi_bbox if roi_bbox is not None else pbox
            )
            vis_vec = (0.5 * vis_vec + 0.5 * vid_vec).astype(np.float32)

        feat, st["prev_state"] = encode_frame_invariant(
            pbox, kps, obj_bbox, st["prev_state"],
            hand_state=hand_vec, visual_roi=vis_vec, kalman_obj_vel=kalman_ov,
        )
        st["feat_buf"].append(feat)

        # Fill preallocated reusable (1, T, in_dim) tensor in-place (zero per-frame alloc)
        head_device = next(self.head.parameters()).device
        seq_np_buf, seq_cpu_buf, seq_dev_buf = self._ensure_seq_buffers(head_device)
        in_dim = seq_np_buf.shape[1]
        buf = st["feat_buf"]
        n_buf = len(buf)
        pad_n = self.seq_len - n_buf
        if pad_n > 0:
            first_f = buf[0][:in_dim]
            seq_np_buf[:pad_n] = first_f
            for i, f in enumerate(buf):
                seq_np_buf[pad_n + i] = f[:in_dim]
        else:
            for i, f in enumerate(buf):
                seq_np_buf[i] = f[:in_dim]

        if seq_dev_buf is not seq_cpu_buf:
            seq_dev_buf.copy_(seq_cpu_buf, non_blocking=True)
        logits = self.head(seq_dev_buf)
        probs = F.softmax(logits, dim=1)[0].cpu().numpy()

        frame_scores = {c: float(probs[i]) for i, c in enumerate(HOI_CLASSES)}

        # Recent-object presence gate + stationary hand-contact consistency:
        #   1) No object anywhere in window -> suppress `holding` (prevents empty hand-to-face false positives).
        #   2) Confirmed object actively inside/at a stationary hand -> prevent unfamiliar wrist angles
        #      (e.g. holding high near head or tilted sideways) from misclassifying gripped objects as `no_interaction`.
        vis_hits = sum(1 for f in st["feat_buf"] if f[51] > 0.5)
        self._last_obj_vis_ratio = vis_hits / max(len(st["feat_buf"]), 1)
        if vis_hits == 0:
            suppressed = frame_scores["holding"] * 0.95
            frame_scores["holding"] -= suppressed
            frame_scores["no_interaction"] += suppressed
            if st["frames_since_obj"] >= OBJECT_GRACE_DYNAMIC:
                for dyn_cls in ("throwing", "catching"):
                    sup_d = frame_scores[dyn_cls] * 0.95
                    frame_scores[dyn_cls] -= sup_d
                    frame_scores["no_interaction"] += sup_d
            tot = sum(frame_scores.values()) + 1e-9
            frame_scores = {c: v / tot for c, v in frame_scores.items()}
        elif obj_bbox is not None and self._last_obj_vis_ratio >= 0.40:
            # Indices in feat: 59=l_in_obj, 63=r_in_obj, 64=min_w2o_dist, 71=max_w_speed, 75=obj_speed, 78=rel_speed
            in_hand = (feat[59] > 0.5) or (feat[63] > 0.5) or (feat[64] < 0.70)
            coupled = (feat[78] < 0.15) and (feat[75] < 0.18) and (feat[71] < 0.20)
            if in_hand and coupled and frame_scores["no_interaction"] > 0.15:
                shift = frame_scores["no_interaction"] * 0.75
                frame_scores["no_interaction"] -= shift
                frame_scores["holding"] += shift
                tot = sum(frame_scores.values()) + 1e-9
                frame_scores = {c: v / tot for c, v in frame_scores.items()}

        smoothed = st["smoother"].update(frame_scores)
        best = max(smoothed, key=smoothed.get)
        self._last_latency_ms = (_time.monotonic() - t0) * 1000.0

        # Prune stale per-person states occasionally
        if self._fidx % 30 == 0:
            stale = [k for k, v in self._track_states.items() if self._fidx - v["last_seen"] > 30]
            for k in stale:
                del self._track_states[k]

        return HOIResult(
            hoi_class=best,
            confidence=round(smoothed[best], 3),
            scores=smoothed,
            person_bbox=pbox,
            ball_bbox=obj_bbox,
            keypoints=kps,
            frame_idx=self._fidx,
            person_track_id=pid,
            object_track_id=oid,
            object_label=olbl,
            roi_bbox=roi_bbox,
            latency_ms=self._last_latency_ms,
        )

    def save_head(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({
            "state_dict": self.head.state_dict(),
            "arch": getattr(self.head, "arch_name", self.hoi_arch),
            "in_dim": self.head.in_dim,
            "d_model": self.head.d_model,
            "seq_len": self.seq_len,
            "classes": HOI_CLASSES,
        }, path)
        self.checkpoint_path = path
        print(f"[HOI] HOI head ({getattr(self.head, 'arch_name', self.hoi_arch)}) saved → {path}")

    def load_head(self, path: str):
        try:
            ckpt = torch.load(path, map_location=self.device_str, weights_only=False)
            if isinstance(ckpt, dict) and "state_dict" in ckpt:
                state = ckpt["state_dict"]
                arch = ckpt.get("arch", "tcn")
                in_dim = int(ckpt.get("in_dim", FEAT_DIM))
                d_model = int(ckpt.get("d_model", self.d_model))
                cur_arch = getattr(self.head, "arch_name", self.hoi_arch)
                if arch != cur_arch or in_dim != self.head.in_dim or d_model != self.head.d_model:
                    dev = next(self.head.parameters()).device
                    self.head = build_hoi_head(arch=arch, in_dim=in_dim, d_model=d_model, num_classes=NUM_HOI).to(dev)
                    self.hoi_arch = arch
            else:
                state = ckpt
            self.head.load_state_dict(state)
            self.checkpoint_path = path
            print(f"[HOI] HOI head ({getattr(self.head, 'arch_name', self.hoi_arch)}) loaded ← {path}")
        except Exception as e:
            print(f"[HOI] Could not load HOI head ({path}): {e}")
            print("[HOI] Tip: retrain with `python test_hoi.py --train` for the new temporal head.")


class HOIDetector:
    """Backward-compatible wrapper around `OnePassHOINet` used by `test_hoi.py`."""
    def __init__(
        self,
        hoi_head_path:    Optional[str] = None,
        backend:          Optional[PerceptionBackend] = None,
        backend_name:     str = "ultralytics",
        yolo_path:        str = "yolov8n-pose.pt",
        yolo_det_path:    str = "yolov8n.pt",
        det_prompts:      Optional[List[str]] = None,
        imgsz:            int = YOLO_IMGSZ,
        hoi_arch:         str = "hybrid",
        use_video_stream: bool = False,
        parallel:         "bool | str" = "auto",
        device:           str = "cuda" if torch.cuda.is_available() else "cpu",
        conf:             float = 0.40,
        smooth_alpha:     float = 0.50,
    ):
        self.device = device
        self.conf = conf
        self.net = OnePassHOINet(
            backend=backend,
            backend_name=backend_name,
            yolo_pose_path=yolo_path,
            yolo_det_path=yolo_det_path,
            det_prompts=det_prompts,
            imgsz=imgsz,
            hoi_arch=hoi_arch,
            smooth_alpha=smooth_alpha,
            use_video_stream=use_video_stream,
            parallel=parallel,
            device=device,
        ).to(device)
        self.net._ensure_perception()
        if hoi_head_path:
            self.net.load_head(hoi_head_path)
        else:
            print("[HOI] No HOI head weights given — using random weights.")
        self.head = self.net.head
        self.head.eval()
        print(f"[HOI] Ready on {device}.")

    def switch_backend(self, **kwargs):
        self.net.switch_backend(**kwargs)

    def benchmark_imgsz(self, **kwargs):
        return self.net.benchmark_imgsz(**kwargs)

    def model_info(self) -> dict:
        return self.net.model_info()

    def predict(self, frame_bgr: np.ndarray, debug: bool = False) -> HOIResult:
        return self.net.predict(frame_bgr, debug=debug)

    def reset(self):
        self.net.reset_temporal_state()

    def train_mode(self):
        self.head.train()

    def eval_mode(self):
        self.head.eval()

    def save_head(self, path: str):
        self.net.save_head(path)


def model_summary(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] {model.__class__.__name__}: total={total:,} params  trainable={trainable:,}")


# ══════════════════════════════════════════════════════════════
# Clip Extraction, Caching & Sequence Augmentation
# ══════════════════════════════════════════════════════════════
def _load_frame_intervals(clip_dir: Path, n_frames: int, default_lbl: int) -> Tuple[np.ndarray, bool]:
    """
    Load optional frame-accurate action intervals from `<clip_dir>/intervals.json`.
    Format: `[{"start": 0, "end": 22, "label": "holding"}, {"start": 23, "end": 36, "label": "throwing"}, ...]`
    Returns `(frame_labels [N], has_intervals)`.
    """
    arr = np.full((n_frames,), default_lbl, dtype=np.int64)
    ipath = clip_dir / "intervals.json"
    if not ipath.exists():
        return arr, False
    try:
        items = json.loads(ipath.read_text())
        if not isinstance(items, list) or not items:
            return arr, False
        for seg in items:
            lbl_name = str(seg.get("label", seg.get("action", ""))).strip()
            if lbl_name not in HOI_IDX:
                continue
            s = max(0, int(seg.get("start", seg.get("start_frame", 0))))
            e = min(n_frames - 1, int(seg.get("end", seg.get("end_frame", n_frames - 1))))
            if e >= s:
                arr[s:e + 1] = HOI_IDX[lbl_name]
        return arr, True
    except Exception:
        return arr, False
def _discover_clips(data_root: str) -> List[Tuple[str, int, List[str]]]:
    root = Path(data_root)
    clips: List[Tuple[str, int, List[str]]] = []
    for lbl_idx, label in enumerate(HOI_CLASSES):
        lbl_dir = root / label
        if not lbl_dir.exists():
            continue
        # Group by parent directory (e.g. clip_0001_frames/)
        by_dir: Dict[Path, List[str]] = {}
        for fpath in sorted(lbl_dir.rglob("*.jpg")):
            by_dir.setdefault(fpath.parent, []).append(str(fpath))
        for cdir in sorted(by_dir.keys()):
            frames = sorted(by_dir[cdir])
            if len(frames) >= 2:
                clip_key = f"{label}__{cdir.name}"
                clips.append((clip_key, lbl_idx, frames))
    return clips


def _extract_or_load_clips(
    data_root: str,
    backend: Optional[PerceptionBackend] = None,
    backend_name: str = "ultralytics",
    yolo_pose_path: str = "yolov8n-pose.pt",
    yolo_det_path: str = "yolov8n.pt",
    det_prompts: Optional[List[str]] = None,
    imgsz: int = YOLO_IMGSZ,
    device: str = "cpu",
    force_reextract: bool = False,
) -> List[dict]:
    """
    Extract raw per-frame person bboxes, keypoints, and object bboxes through
    the configured `PerceptionBackend` (with tight wrist ROI + BoxTracker),
    and cache each clip to `data/.hoi_cache/*.npz`.
    """
    clips_meta = _discover_clips(data_root)
    if not clips_meta:
        return []

    cache_dir = Path(data_root) / ".hoi_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    active_backend: Optional[PerceptionBackend] = backend
    owns_backend = False
    prompt_sig = ",".join(det_prompts) if det_prompts else ""
    cache_prefix = (
        backend.cache_id if backend is not None else
        f"v4_overhaul_sz{imgsz}:{backend_name}:{Path(yolo_pose_path).name}:{Path(yolo_det_path).name}:{prompt_sig}"
    )

    loaded: List[dict] = []
    to_extract = 0
    hand_analyzer = HandStateAnalyzer(use_mediapipe=False)

    try:
        for clip_key, lbl_idx, frames in clips_meta:
            clip_dir = Path(frames[0]).parent
            frame_labels, has_intervals = _load_frame_intervals(clip_dir, len(frames), lbl_idx)
            sig_raw = f"{cache_prefix}:{clip_key}:{len(frames)}"
            sig = hashlib.md5(sig_raw.encode()).hexdigest()[:8]
            cache_path = cache_dir / f"{clip_key}_{sig}.npz"

            if cache_path.exists() and not force_reextract:
                arr = np.load(cache_path)
                pboxes_c = arr["pboxes"].astype(np.float32)
                kps_c = arr["kps"].astype(np.float32)
                obj_bboxes_c = arr["obj_bboxes"].astype(np.float32)
                obj_valid_c = arr["obj_valid"].astype(np.float32)
                hand_c = arr["hand_feats"].astype(np.float32) if "hand_feats" in arr.files else None
                vis_c = arr["vis_feats"].astype(np.float32) if "vis_feats" in arr.files else None
                feats_c = (
                    arr["feats"].astype(np.float32)
                    if "feats" in arr.files and arr["feats"].shape[1] == FEAT_DIM
                    else encode_sequence_invariant(pboxes_c, kps_c, obj_bboxes_c, obj_valid_c, hand_seq=hand_c, vis_seq=vis_c)
                )
                loaded.append({
                    "clip_key": clip_key,
                    "label": int(lbl_idx),
                    "frame_labels": frame_labels,
                    "has_intervals": has_intervals,
                    "pboxes": pboxes_c,
                    "kps": kps_c,
                    "obj_bboxes": obj_bboxes_c,
                    "obj_valid": obj_valid_c,
                    "hand_feats": hand_c,
                    "vis_feats": vis_c,
                    "feats": feats_c,
                    "W": int(arr["W"]),
                    "H": int(arr["H"]),
                    "motion": arr["motion"].astype(np.float32),
                })
                continue

            if active_backend is None:
                active_backend = create_perception_backend(
                    backend_name=backend_name,
                    pose_model=yolo_pose_path,
                    det_model=yolo_det_path,
                    det_prompts=det_prompts,
                    imgsz=imgsz,
                    device=device,
                    parallel=False,
                )
                owns_backend = True
                print(f"[Cache] Extracting 125d multi-modal trajectories with [{active_backend.name}] into {cache_dir} (one-time)...")

            to_extract += 1
            N = len(frames)
            pboxes = np.zeros((N, 4), dtype=np.float32)
            kps_arr = np.zeros((N, NUM_KP, 3), dtype=np.float32)
            obj_bboxes = np.zeros((N, 4), dtype=np.float32)
            obj_valid = np.zeros((N,), dtype=np.float32)
            hand_arr = np.zeros((N, HAND_STATE_DIM), dtype=np.float32)
            vis_arr = np.zeros((N, VISUAL_ROI_DIM), dtype=np.float32)
            W_ref, H_ref = 640, 480

            person_tr = KalmanBoxTracker(iou_thresh=0.22, max_dist_ratio=1.6, max_age=10)
            obj_tr = KalmanBoxTracker(iou_thresh=0.12, max_dist_ratio=2.5, max_age=8)
            scorer = PairwiseInteractionScorer()
            primary_pid = None
            last_oid = None
            last_roi_person = None

            for fi, fpath in enumerate(frames):
                frame = cv2.imread(fpath)
                if frame is None:
                    continue
                H, W = frame.shape[:2]
                W_ref, H_ref = W, H
                roi_tuple = (
                    compute_person_wrist_roi(last_roi_person[0], last_roi_person[1], W, H)
                    if last_roi_person is not None else None
                )
                det_out = active_backend.detect(frame, roi_bbox=roi_tuple, debug=False)
                persons = person_tr.update(det_out.persons)
                objects = obj_tr.update(det_out.objects)

                if persons:
                    person = None
                    if primary_pid is not None:
                        for p in persons:
                            if p.get("track_id") == primary_pid:
                                person = p
                                break
                    if person is None:
                        person = persons[0]
                        primary_pid = person.get("track_id")
                    pboxes[fi] = person["bbox"]
                    kps_arr[fi] = person["kps"]
                    last_roi_person = (person["bbox"].copy(), person["kps"].copy())

                    hands = estimate_hand_points(person["kps"], conf_thresh=0.12)
                    chosen_obj = scorer.select_best(
                        person, objects, hands,
                        preferred_obj_id=last_oid,
                        max_dist_ratio=WRIST_SEARCH_RATIO,
                    )
                    ob_box = None
                    if chosen_obj is not None:
                        ob_box = chosen_obj["bbox"]
                        obj_bboxes[fi] = ob_box
                        obj_valid[fi] = 1.0
                        last_oid = chosen_obj.get("track_id")

                    _, _, t_scale = _torso_frame(person["bbox"], person["kps"])
                    hand_arr[fi] = hand_analyzer.analyze(frame, person["kps"], hands, ob_box, t_scale)

                    if det_out.visual_pooler is not None and (hands or ob_box is not None):
                        dom_hbox = None
                        if hands:
                            hx, hy = next(iter(hands.values()))
                            hr = max(20.0, 0.35 * t_scale)
                            dom_hbox = np.array([max(0.0, hx - hr), max(0.0, hy - hr), min(float(W), hx + hr), min(float(H), hy + hr)], dtype=np.float32)
                        vis_arr[fi] = det_out.visual_pooler.pool_visual_token(dom_hbox, ob_box, W, H)
                else:
                    pboxes[fi] = np.array([0, 0, W, H], dtype=np.float32)

            seq_feats = encode_sequence_invariant(pboxes, kps_arr, obj_bboxes, obj_valid, hand_seq=hand_arr, vis_seq=vis_arr)
            # indices: 71=max_w_speed, 75=obj_speed, 76=d_min_dist, 78=rel_speed, 79=closing_speed, 80=obj_accel, 91=vz_closing_3d
            if lbl_idx == HOI_IDX["catching"]:
                catch_sig = (
                    np.maximum(0.0, seq_feats[:, 79]) * 2.0
                    + np.maximum(0.0, -seq_feats[:, 76]) * 1.5
                    + np.maximum(0.0, -seq_feats[:, 80]) * 1.5
                    + np.maximum(0.0, seq_feats[:, 91]) * 1.0
                    + seq_feats[:, 78] * 0.5
                )
                motion = catch_sig if float(catch_sig.max()) > 1e-3 else (
                    seq_feats[:, 71] + seq_feats[:, 75] + np.abs(seq_feats[:, 76])
                )
            else:
                motion = seq_feats[:, 71] + seq_feats[:, 75] + np.abs(seq_feats[:, 76]) + seq_feats[:, 78] * 0.5 + np.abs(seq_feats[:, 91]) * 0.5

            np.savez_compressed(
                cache_path,
                pboxes=pboxes,
                kps=kps_arr,
                obj_bboxes=obj_bboxes,
                obj_valid=obj_valid,
                hand_feats=hand_arr,
                vis_feats=vis_arr,
                feats=seq_feats.astype(np.float32),
                W=np.int32(W_ref),
                H=np.int32(H_ref),
                motion=motion.astype(np.float32),
            )
            loaded.append({
                "clip_key": clip_key,
                "label": int(lbl_idx),
                "frame_labels": frame_labels,
                "has_intervals": has_intervals,
                "pboxes": pboxes,
                "kps": kps_arr,
                "obj_bboxes": obj_bboxes,
                "obj_valid": obj_valid,
                "hand_feats": hand_arr,
                "vis_feats": vis_arr,
                "feats": seq_feats.astype(np.float32),
                "W": W_ref,
                "H": H_ref,
                "motion": motion.astype(np.float32),
            })
            if to_extract % 10 == 0:
                print(f"  [Cache] Extracted {to_extract} clips so far...")
    finally:
        hand_analyzer.close()
        if active_backend is not None and owns_backend:
            active_backend.close()

    if to_extract > 0:
        print(f"[Cache] Finished extracting {to_extract} new clips ({len(loaded)} total).")
    return loaded


def _augment_raw_window(
    pboxes: np.ndarray,
    kps: np.ndarray,
    obj_bboxes: np.ndarray,
    obj_valid: np.ndarray,
    W: int,
    H: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Sequence-consistent geometric & detection-dropout augmentations:
      - 50% horizontal mirror flip (with COCO left/right keypoint swap)
      - Random slight 2D rotation (±10°) & scale jitter (0.9–1.1) around clip center
      - Keypoint & bbox Gaussian jitter
      - Random object / wrist dropout to simulate motion blur / missed detections
    """
    pboxes = pboxes.copy()
    kps = kps.copy()
    obj_bboxes = obj_bboxes.copy()
    obj_valid = obj_valid.copy()
    T = len(pboxes)

    # 1) Horizontal flip (doubles effective data & prevents handedness overfitting)
    if random.random() < 0.5:
        pboxes[:, [0, 2]] = W - pboxes[:, [2, 0]]
        obj_bboxes[:, [0, 2]] = W - obj_bboxes[:, [2, 0]]
        vis = kps[:, :, 2] > 0.05
        kps[:, :, 0] = np.where(vis, W - kps[:, :, 0], kps[:, :, 0])
        for li, ri in KP_FLIP_PAIRS:
            tmp = kps[:, li, :].copy()
            kps[:, li, :] = kps[:, ri, :]
            kps[:, ri, :] = tmp

    # 2) Wider 2D rotation (±22 deg) + scale jitter around mean person center
    #    (teaches invariance to tilted wrist / raised-arm holding angles)
    if random.random() < 0.75:
        angle = math.radians(random.uniform(-22.0, 22.0))
        sc = random.uniform(0.88, 1.12)
        ca, sa = math.cos(angle) * sc, math.sin(angle) * sc
        cx0 = float(np.mean((pboxes[:, 0] + pboxes[:, 2]) / 2.0))
        cy0 = float(np.mean((pboxes[:, 1] + pboxes[:, 3]) / 2.0))

        dx = kps[:, :, 0] - cx0
        dy = kps[:, :, 1] - cy0
        vis = kps[:, :, 2] > 0.05
        kps[:, :, 0] = np.where(vis, cx0 + ca * dx - sa * dy, kps[:, :, 0])
        kps[:, :, 1] = np.where(vis, cy0 + sa * dx + ca * dy, kps[:, :, 1])

        # Rotate object centers and scale sizes
        ocx = (obj_bboxes[:, 0] + obj_bboxes[:, 2]) / 2.0
        ocy = (obj_bboxes[:, 1] + obj_bboxes[:, 3]) / 2.0
        ow = (obj_bboxes[:, 2] - obj_bboxes[:, 0]) * sc
        oh = (obj_bboxes[:, 3] - obj_bboxes[:, 1]) * sc
        odx, ody = ocx - cx0, ocy - cy0
        nocx = cx0 + ca * odx - sa * ody
        nocy = cy0 + sa * odx + ca * ody
        obj_bboxes[:, 0] = nocx - ow / 2.0
        obj_bboxes[:, 2] = nocx + ow / 2.0
        obj_bboxes[:, 1] = nocy - oh / 2.0
        obj_bboxes[:, 3] = nocy + oh / 2.0

    # 3) Keypoint & object Gaussian noise
    kp_noise = np.random.normal(0.0, 2.5, size=(T, NUM_KP, 2)).astype(np.float32)
    vis = (kps[:, :, 2:3] > 0.15).astype(np.float32)
    kps[:, :, :2] += kp_noise * vis
    obj_bboxes += np.random.normal(0.0, 2.0, size=obj_bboxes.shape).astype(np.float32)

    # 4) Detection dropout (1–4 frames) to simulate motion blur / momentary YOLO misses
    # Preserve at least 1 visible object frame if the window had detections so
    # positive interaction samples don't accidentally become empty-hand samples.
    if random.random() < 0.25 and T >= 4 and float(obj_valid.sum()) > 1.5:
        drop_len = random.randint(1, min(4, T // 3))
        start = random.randint(0, T - drop_len)
        cand = obj_valid.copy()
        cand[start:start + drop_len] = 0.0
        if float(cand.sum()) >= 1.0:
            obj_valid = cand
    if random.random() < 0.20 and T >= 4:
        wr = random.choice([9, 10])
        drop_len = random.randint(1, min(4, T // 3))
        start = random.randint(0, T - drop_len)
        kps[start:start + drop_len, wr, 2] = 0.0

    return pboxes, kps, obj_bboxes, obj_valid


def _active_motion_bounds(motion: np.ndarray, min_span: int) -> Tuple[int, int]:
    """
    Trim idle start/end frames of a 3s dynamic clip around its peak motion region.
    Returns inclusive-exclusive [lo, hi) frame bounds guaranteed to be >= min_span.
    """
    n = len(motion)
    if n <= min_span or float(motion.max()) <= 1e-4:
        return 0, n
    win = min(min_span, n)
    energy = np.convolve(motion, np.ones(win, dtype=np.float32) / win, mode="valid")
    peak_start = int(np.argmax(energy))
    peak_center = peak_start + win // 2
    half_keep = max(min_span, int(round(win * 1.4)))
    lo = max(0, peak_center - half_keep)
    hi = min(n, peak_center + half_keep)
    if hi - lo < min_span:
        lo = max(0, min(lo, n - min_span))
        hi = min(n, lo + min_span)
    return lo, hi


def _sample_window_indices(
    n_frames: int,
    seq_len: int,
    motion: np.ndarray,
    label: int,
    train: bool,
    window_idx: int = 0,
    windows_per_clip: int = 1,
) -> np.ndarray:
    """
    Select `seq_len` frame indices from a clip:
      - Trims idle start/end frames for dynamic classes (`throwing`, `catching`)
        around peak wrist/object motion.
      - During training: random speed perturbation (0.75x–1.25x) and motion-biased
        random start offsets.
      - During validation: deterministic evenly-spaced / peak-centered windows.
    """
    if n_frames <= 1:
        return np.zeros(seq_len, dtype=np.int64)

    lo, hi = (
        _active_motion_bounds(motion, seq_len)
        if label in DYNAMIC_CLASSES
        else (0, n_frames)
    )
    sub_n = hi - lo
    sub_motion = motion[lo:hi]

    if train:
        speed = random.uniform(0.75, 1.25)
        span = max(2, int(round(seq_len * speed)))
        span = min(span, sub_n)

        if label in DYNAMIC_CLASSES and sub_n > span and float(sub_motion.max()) > 1e-4:
            kernel = np.ones(span, dtype=np.float32) / span
            energy = np.convolve(sub_motion, kernel, mode="valid")
            probs = (energy + 1e-4) ** 2
            probs /= probs.sum()
            start = lo + int(np.random.choice(len(probs), p=probs))
        else:
            start = lo + random.randint(0, max(0, sub_n - span))

        idxs = np.linspace(start, min(n_frames - 1, start + span - 1), seq_len)
        return np.round(idxs).astype(np.int64)

    # Deterministic validation sampling
    span = min(seq_len, sub_n)
    if label in DYNAMIC_CLASSES and sub_n > span and float(sub_motion.max()) > 1e-4:
        kernel = np.ones(span, dtype=np.float32) / span
        energy = np.convolve(sub_motion, kernel, mode="valid")
        peak_start = lo + int(np.argmax(energy))
        if windows_per_clip == 1:
            start = peak_start
        else:
            offset = (window_idx - windows_per_clip // 2) * max(1, span // 3)
            start = int(np.clip(peak_start + offset, lo, hi - span))
    else:
        max_start = max(0, sub_n - span)
        if windows_per_clip <= 1:
            start = lo + max_start // 2
        else:
            start = lo + int(round(window_idx * max_start / (windows_per_clip - 1)))

    idxs = np.linspace(start, min(n_frames - 1, start + span - 1), seq_len)
    return np.round(idxs).astype(np.int64)


# ══════════════════════════════════════════════════════════════
# Dataset & Loss
# ══════════════════════════════════════════════════════════════
class HOIDataset(torch.utils.data.Dataset):
    """
    Clip-level temporal sequence dataset:
      - Uses BOTH yolov8n-pose.pt and yolov8n.pt (cached in data/.hoi_cache/).
      - Stratified clip-level split (`split="train" | "val" | "all"`), with optional
        `k_folds` / `fold_idx` for GroupKFold cross-validation.
      - Supports single-window mode (`bag_size=1`, shape `[T, FEAT_DIM]`) or
        Multiple Instance Learning mode (`bag_size>1`, shape `[K, T, FEAT_DIM]`).
    """
    def __init__(
        self,
        data_root:        str = "data",
        split:            str = "train",
        val_ratio:        float = 0.20,
        k_folds:          Optional[int] = None,
        fold_idx:         int = 0,
        seq_len:             int = SEQ_LEN,
        windows_per_clip:    int = 6,
        bag_size:            int = 3,
        empty_hand_neg_prob: float = 0.18,
        seed:                int = 42,
        backend:             Optional[PerceptionBackend] = None,
        backend_name:        str = "ultralytics",
        yolo_path:           str = "yolov8n-pose.pt",
        yolo_det_path:       str = "yolov8n.pt",
        det_prompts:         Optional[List[str]] = None,
        imgsz:               int = YOLO_IMGSZ,
        device:              str = "cpu",
        force_reextract:     bool = False,
        **kwargs,
    ):
        self.split = split
        self.seq_len = seq_len
        self.bag_size = max(1, int(bag_size))
        self.train_mode = (split == "train")
        self.empty_hand_neg_prob = empty_hand_neg_prob if self.train_mode else 0.0
        self.windows_per_clip = windows_per_clip if self.train_mode else 1

        all_clips = _extract_or_load_clips(
            data_root=data_root,
            backend=backend,
            backend_name=backend_name,
            yolo_pose_path=yolo_path,
            yolo_det_path=yolo_det_path,
            det_prompts=det_prompts,
            imgsz=imgsz,
            device=device,
            force_reextract=force_reextract,
        )

        # Deterministic stratified split by clip_id (never splits frames of same clip!)
        rng = random.Random(seed)
        by_class: Dict[int, List[dict]] = {i: [] for i in range(NUM_HOI)}
        for c in all_clips:
            by_class[c["label"]].append(c)

        selected: List[dict] = []
        for cls_idx in range(NUM_HOI):
            cls_clips = list(by_class[cls_idx])
            rng.shuffle(cls_clips)
            if split == "all" or len(cls_clips) <= 1:
                selected.extend(cls_clips)
            elif k_folds is not None and k_folds > 1:
                # Stratified GroupKFold by clip
                fold_val = [c for i, c in enumerate(cls_clips) if i % k_folds == (fold_idx % k_folds)]
                fold_tr = [c for i, c in enumerate(cls_clips) if i % k_folds != (fold_idx % k_folds)]
                if not fold_val:
                    fold_val, fold_tr = cls_clips[:1], cls_clips[1:]
                selected.extend(fold_val if split == "val" else fold_tr)
            else:
                n_val = max(1, int(round(len(cls_clips) * val_ratio)))
                if split == "val":
                    selected.extend(cls_clips[:n_val])
                else:
                    selected.extend(cls_clips[n_val:])

        self.clips = selected
        counts = ", ".join(
            f"{HOI_CLASSES[i]}:{sum(1 for c in self.clips if c['label'] == i)}"
            for i in range(NUM_HOI)
        )
        print(
            f"[Dataset:{split}] {len(self.clips)} clips × {self.windows_per_clip} samples "
            f"(bag_size={self.bag_size}) = {len(self)} items  ({counts})"
        )

    def class_counts(self) -> np.ndarray:
        counts = np.zeros(NUM_HOI, dtype=np.float32)
        for c in self.clips:
            counts[c["label"]] += 1.0
        return counts

    def __len__(self) -> int:
        return len(self.clips) * self.windows_per_clip

    def _build_one_window(
        self,
        clip: dict,
        win_idx: int,
        total_wins: int,
        force_empty_hand: bool = False,
    ) -> Tuple[np.ndarray, int]:
        n_fr = len(clip["pboxes"])
        has_iv = bool(clip.get("has_intervals", False))
        if has_iv:
            # Dense frame-interval mode: sample across the full clip and take the
            # frame-accurate ground-truth label at the causal decision frame!
            span = min(self.seq_len, n_fr)
            if self.train_mode:
                # Oversample dynamic interval frames 50% of the time so short 8-frame throws/catches shine
                fl = clip["frame_labels"]
                dyn_idxs = np.where((fl == HOI_IDX["throwing"]) | (fl == HOI_IDX["catching"]))[0]
                if len(dyn_idxs) > 0 and random.random() < 0.55:
                    end_f = int(random.choice(dyn_idxs))
                    start = max(0, end_f - span + 1)
                else:
                    start = random.randint(0, max(0, n_fr - span))
            else:
                max_s = max(0, n_fr - span)
                start = max_s // 2 if total_wins <= 1 else int(round(win_idx * max_s / (total_wins - 1)))
            idxs = np.linspace(start, min(n_fr - 1, start + span - 1), self.seq_len).round().astype(np.int64)
            win_label = int(clip["frame_labels"][idxs[-1]])
        else:
            idxs = _sample_window_indices(
                n_frames=n_fr,
                seq_len=self.seq_len,
                motion=clip["motion"],
                label=clip["label"],
                train=self.train_mode,
                window_idx=win_idx,
                windows_per_clip=total_wins,
            )
            win_label = int(clip["label"])

        if not self.train_mode and not force_empty_hand and "feats" in clip:
            return clip["feats"][idxs].copy(), win_label

        pboxes = clip["pboxes"][idxs]
        kps = clip["kps"][idxs]
        obj_bboxes = clip["obj_bboxes"][idxs]
        obj_valid = np.zeros_like(clip["obj_valid"][idxs]) if force_empty_hand else clip["obj_valid"][idxs]
        hand_sub = clip["hand_feats"][idxs].copy() if clip.get("hand_feats") is not None else None
        vis_sub = clip["vis_feats"][idxs].copy() if clip.get("vis_feats") is not None else None

        if self.train_mode:
            pboxes, kps, obj_bboxes, obj_valid = _augment_raw_window(
                pboxes, kps, obj_bboxes, obj_valid, clip["W"], clip["H"]
            )
            if vis_sub is not None:
                vis_sub += np.random.normal(0.0, 0.03, size=vis_sub.shape).astype(np.float32)
            if force_empty_hand:
                obj_valid[:] = 0.0
                if vis_sub is not None:
                    vis_sub[:] = 0.0
                win_label = HOI_IDX["no_interaction"]

        seq_feat = encode_sequence_invariant(pboxes, kps, obj_bboxes, obj_valid, hand_seq=hand_sub, vis_seq=vis_sub)
        return seq_feat, win_label

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        clip = self.clips[idx // self.windows_per_clip]
        win_idx = idx % self.windows_per_clip
        label = clip["label"]

        force_empty = False
        if self.train_mode and self.empty_hand_neg_prob > 0.0:
            if label == HOI_IDX["holding"] and random.random() < self.empty_hand_neg_prob:
                force_empty = True
            elif label in DYNAMIC_CLASSES and random.random() < (self.empty_hand_neg_prob * 0.45):
                force_empty = True

        # Clips with exact frame-level `intervals.json` use dense causal window supervision
        if self.bag_size <= 1 or clip.get("has_intervals", False):
            seq_feat, win_lbl = self._build_one_window(clip, win_idx, self.windows_per_clip, force_empty_hand=force_empty)
            if self.bag_size <= 1:
                return torch.from_numpy(seq_feat), torch.tensor(win_lbl, dtype=torch.long)
            # Tile into (1-like bag of identical target) or K jittered windows around same interval
            bag = np.stack([seq_feat] * self.bag_size, axis=0)
            return torch.from_numpy(bag), torch.tensor(win_lbl, dtype=torch.long)

        windows_and_lbls = [
            self._build_one_window(clip, k, self.bag_size, force_empty_hand=force_empty)
            for k in range(self.bag_size)
        ]
        bag = np.stack([w for w, _ in windows_and_lbls], axis=0)
        final_lbl = HOI_IDX["no_interaction"] if force_empty else label
        return torch.from_numpy(bag), torch.tensor(final_lbl, dtype=torch.long)


class HOILoss(nn.Module):
    """
    Focal + Label-Smoothed Cross-Entropy Loss (`gamma=1.5`).
    Focuses gradient updates on hard boundary transitions (e.g. `catching` vs `holding`
    and `throwing` release frames) without overfitting easy idle frames.
    """
    def __init__(
        self,
        class_weights: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.06,
        focal_gamma: float = 1.5,
    ):
        super().__init__()
        self.class_weights = class_weights
        self.label_smoothing = label_smoothing
        self.focal_gamma = focal_gamma

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits, labels,
            weight=self.class_weights,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        if self.focal_gamma <= 0.0:
            return ce.mean()
        probs = F.softmax(logits, dim=-1)
        pt = probs.gather(1, labels.unsqueeze(1)).squeeze(1).clamp(1e-5, 1.0)
        focal_factor = (1.0 - pt) ** self.focal_gamma
        return (focal_factor * ce).mean()


def _macro_f1(preds: np.ndarray, labels: np.ndarray, num_classes: int = NUM_HOI) -> float:
    f1s = []
    for c in range(num_classes):
        tp = int(((preds == c) & (labels == c)).sum())
        fp = int(((preds == c) & (labels != c)).sum())
        fn = int(((preds != c) & (labels == c)).sum())
        denom = 2 * tp + fp + fn
        if denom > 0:
            f1s.append(2.0 * tp / denom)
    return float(np.mean(f1s)) if f1s else 0.0


# ══════════════════════════════════════════════════════════════
# Trainer & Training Entrypoint
# ══════════════════════════════════════════════════════════════
class HOITrainer:
    """Trainer for `OnePassHOINet` / `HOIHead` with clip-level validation & early stopping."""
    def __init__(
        self,
        model:           nn.Module,
        lr:              float = 1e-3,
        weight_decay:    float = 1e-2,
        label_smoothing: float = 0.08,
        device:          str = "cpu",
        checkpoint_dir:  str = "checkpoints",
        class_weights:   Optional[torch.Tensor] = None,
    ):
        self.model = model.to(device)
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)

        cw = class_weights.to(device) if class_weights is not None else None
        self.criterion = HOILoss(class_weights=cw, label_smoothing=label_smoothing).to(device)
        head_params = model.head.parameters() if hasattr(model, "head") else model.parameters()
        self.optimizer = torch.optim.AdamW(head_params, lr=lr, weight_decay=weight_decay)

    def save(self, path: str):
        if hasattr(self.model, "save_head"):
            self.model.save_head(path)
        else:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            torch.save(self.model.state_dict(), path)

    def load(self, path: str):
        if hasattr(self.model, "load_head"):
            self.model.load_head(path)
        else:
            self.model.load_state_dict(torch.load(path, map_location=self.device, weights_only=False))

    @torch.no_grad()
    def evaluate(self, val_loader) -> Tuple[float, float, float]:
        self.model.eval()
        total_loss = 0.0
        all_preds, all_labels = [], []
        for seq_x, labels in val_loader:
            seq_x = seq_x.to(self.device)
            labels = labels.to(self.device)
            logits = self.model(seq_x)
            loss = self.criterion(logits, labels)
            total_loss += loss.item() * len(labels)
            all_preds.append(logits.argmax(1).cpu().numpy())
            all_labels.append(labels.cpu().numpy())

        if not all_labels:
            return 0.0, 0.0, 0.0
        preds = np.concatenate(all_preds)
        targets = np.concatenate(all_labels)
        avg_loss = total_loss / max(len(targets), 1)
        acc = float((preds == targets).mean())
        f1 = _macro_f1(preds, targets)
        return avg_loss, acc, f1

    def train(
        self,
        train_loader,
        val_loader=None,
        epochs: int = 40,
        save_path: Optional[str] = None,
        patience: int = 12,
    ):
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=max(epochs, 1))
        best_metric = -1.0
        no_improve = 0
        out_path = save_path or os.path.join(self.checkpoint_dir, "hoi_head.pt")

        for epoch in range(epochs):
            self.model.train()
            total_loss = correct = total = 0
            for seq_x, labels in train_loader:
                seq_x = seq_x.to(self.device)
                labels = labels.to(self.device)
                self.optimizer.zero_grad()
                logits = self.model(seq_x)
                loss = self.criterion(logits, labels)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()

                total_loss += loss.item() * len(labels)
                correct += int((logits.argmax(1) == labels).sum().item())
                total += len(labels)

            scheduler.step()
            tr_loss = total_loss / max(total, 1)
            tr_acc = correct / max(total, 1)
            lr_now = self.optimizer.param_groups[0]["lr"]

            if val_loader is not None and len(val_loader) > 0:
                val_loss, val_acc, val_f1 = self.evaluate(val_loader)
                print(
                    f"Epoch {epoch+1:03d}/{epochs}  "
                    f"train_loss={tr_loss:.4f} acc={tr_acc:.2%}  |  "
                    f"val_loss={val_loss:.4f} acc={val_acc:.2%} macro_f1={val_f1:.3f}  "
                    f"lr={lr_now:.2e}"
                )
                if val_f1 > best_metric:
                    best_metric = val_f1
                    no_improve = 0
                    self.save(out_path)
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        print(f"[Train] Early stopping at epoch {epoch+1} (best val macro_f1={best_metric:.3f}).")
                        break
            else:
                print(
                    f"Epoch {epoch+1:03d}/{epochs}  "
                    f"train_loss={tr_loss:.4f} acc={tr_acc:.2%}  lr={lr_now:.2e}"
                )
                if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
                    self.save(out_path)

        print(f"\n[Train] Done. Best checkpoint: {out_path} (best val macro_f1={best_metric:.3f})")
        return self.model


def train_hoi_head(
    data_root:     str   = "data",
    save_path:     str   = "checkpoints/hoi_head.pt",
    epochs:        int   = 40,
    batch_size:    int   = 16,
    lr:            float = 1e-3,
    device:        str   = "cpu",
    backend:       Optional[PerceptionBackend] = None,
    backend_name:  str   = "ultralytics",
    yolo_path:     str   = "yolov8n-pose.pt",
    yolo_det_path: str   = "yolov8n.pt",
    det_prompts:   Optional[List[str]] = None,
    imgsz:         int   = YOLO_IMGSZ,
    hoi_arch:      str   = "hybrid",
    init_weights:  Optional[str] = None,
    public_weight: float = 0.65,
):
    train_ds = HOIDataset(
        data_root=data_root, split="train", val_ratio=0.20,
        seq_len=SEQ_LEN, windows_per_clip=6,
        backend=backend, backend_name=backend_name,
        yolo_path=yolo_path, yolo_det_path=yolo_det_path,
        det_prompts=det_prompts, imgsz=imgsz, device=device,
    )
    val_ds = HOIDataset(
        data_root=data_root, split="val", val_ratio=0.20,
        seq_len=SEQ_LEN, windows_per_clip=3,
        backend=backend, backend_name=backend_name,
        yolo_path=yolo_path, yolo_det_path=yolo_det_path,
        det_prompts=det_prompts, imgsz=imgsz, device=device,
    )
    if len(train_ds) == 0:
        print("[Train] No data found. Run data_collector.py or dataset_tools.py first.")
        return None

    # Automatic inverse-frequency class weights from clip counts
    counts = train_ds.class_counts()
    inv = np.where(counts > 0, counts.sum() / (NUM_HOI * np.maximum(counts, 1.0)), 1.0)
    class_weights = torch.tensor(inv, dtype=torch.float32)

    # Source-aware sampling: balance public dataset clips (`pub_*`) with local webcam clips
    n_pub = sum(1 for c in train_ds.clips if "__pub_" in c["clip_key"])
    n_loc = len(train_ds.clips) - n_pub
    sampler = None
    if n_pub > 0 and n_loc > 0:
        sample_w = []
        for idx in range(len(train_ds)):
            clip = train_ds.clips[idx // train_ds.windows_per_clip]
            is_pub = "__pub_" in clip["clip_key"]
            sample_w.append(public_weight if is_pub else 1.0)
        sampler = torch.utils.data.WeightedRandomSampler(
            weights=torch.tensor(sample_w, dtype=torch.double),
            num_samples=len(train_ds),
            replacement=True,
        )
        print(f"[Train] Mixed dataset detected: {n_loc} local clips + {n_pub} public clips (public_weight={public_weight})")

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size,
        shuffle=(sampler is None), sampler=sampler, num_workers=0,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=0,
    )

    net = OnePassHOINet(
        backend=backend, backend_name=backend_name,
        yolo_pose_path=yolo_path, yolo_det_path=yolo_det_path,
        det_prompts=det_prompts, imgsz=imgsz, hoi_arch=hoi_arch, device=device,
    ).to(device)
    if init_weights and os.path.exists(init_weights):
        net.load_head(init_weights)
        print(f"[Train] Initialized from pretrained weights: {init_weights}")

    model_summary(net.head)
    print(f"[Train] arch={net.hoi_arch}  epochs={epochs}  device={device}  class_weights={np.round(inv, 2).tolist()}\n")

    trainer = HOITrainer(
        net, lr=lr, weight_decay=1e-2, device=device,
        checkpoint_dir=os.path.dirname(save_path) or "checkpoints",
        class_weights=class_weights,
    )
    trainer.train(train_loader, val_loader=val_loader, epochs=epochs, save_path=save_path)
    return net.head


# ══════════════════════════════════════════════════════════════
# Visualization
# ══════════════════════════════════════════════════════════════
def draw_results(frame: np.ndarray, result: HOIResult, fps: float = 0.0) -> np.ndarray:
    out = frame.copy()
    cls = result.hoi_class
    color = COLORS.get(cls, (180, 180, 180))
    H, W = out.shape[:2]

    if result.ball_bbox is not None:
        x1, y1, x2, y2 = result.ball_bbox.astype(int)
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(W, x2); y2 = min(H, y2)
        if x2 > x1 and y2 > y1:
            cv2.rectangle(out, (x1, y1), (x2, y2), COLORS["ball"], 2)
            obj_lbl = f"object #{result.object_track_id}" if result.object_track_id is not None else "object"
            cv2.putText(out, obj_lbl, (x1, max(y1 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLORS["ball"], 2, cv2.LINE_AA)

    if result.person_bbox is not None:
        x1, y1, x2, y2 = result.person_bbox.astype(int)
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(W, x2); y2 = min(H, y2)
        if x2 > x1 and y2 > y1:
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            bg_y = max(y1 - 24, 0)
            cv2.rectangle(out, (x1, bg_y), (x2, bg_y + 22), color, -1)
            pid_str = f"#{result.person_track_id} " if result.person_track_id is not None else ""
            cv2.putText(out, f"person {pid_str}[{cls}]", (x1 + 4, bg_y + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)

    if result.keypoints is not None:
        kps = result.keypoints
        for i, j in SKELETON_EDGES:
            xi, yi, ci = kps[i]; xj, yj, cj = kps[j]
            if ci > 0.25 and cj > 0.25:
                cv2.line(out, (int(xi), int(yi)), (int(xj), int(yj)),
                         COLORS["skeleton"], 1, cv2.LINE_AA)
        for k in range(NUM_KP):
            x, y, c = kps[k]
            if c > 0.25:
                kc = COLORS["wrist"] if k in (9, 10) else (80, 220, 80)
                cv2.circle(out, (int(x), int(y)), 4, kc, -1)

    ov = out.copy()
    cv2.rectangle(ov, (0, 0), (W, 58), (15, 15, 15), -1)
    cv2.addWeighted(ov, 0.72, out, 0.28, 0, out)
    cv2.putText(out, cls.replace("_", " ").upper(),
                (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)
    cv2.putText(out, f"conf {result.confidence:.0%}  |  FPS {fps:.1f}",
                (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (190, 190, 190), 1, cv2.LINE_AA)

    bx = W - 170
    for i, (c, v) in enumerate(sorted(result.scores.items(), key=lambda t: -t[1])):
        by0 = 8 + i * 22
        cv2.rectangle(out, (bx, by0), (bx + int(v * 148), by0 + 14),
                      COLORS.get(c, (120, 120, 120)), -1)
        cv2.putText(out, f"{c:<16} {v:.2f}", (bx - 2, by0 + 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, (220, 220, 220), 1)
    return out
