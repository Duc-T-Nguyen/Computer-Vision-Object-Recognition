"""
hoi_kinematics.py
=================
High-fidelity tracking, hand-articulation/contact analysis, 3D camera-axis
depth lifting, and learned pairwise <Person, Object> interaction scoring:

  1. `KalmanBoxTracker`: 8-state `[cx, cy, w, h, vx, vy, ax, ay]` Kalman filter
     with optimal Hungarian assignment (`scipy.optimize.linear_sum_assignment`)
     for smooth, jitter-free velocity and acceleration estimates.
  2. `HandStateAnalyzer`: Extracts an 8-dim hand articulation & contact vector
     per frame. Automatically uses MediaPipe Hand Landmarker (21 keypoints/hand)
     if installed, and otherwise uses a fast OpenCV palm/contour grip-aperture
     & hand-object contact descriptor.
  3. `Depth3DEstimator`: Lifts 2D torso/arm foreshortening + apparent object
     scale dynamics (`d(log area)/dt`) into 4-dim 3D camera-axis `(Z)` cues so
     throws and catches directly toward/away from the camera are captured.
  4. `PairwiseInteractionScorer`: Scores all `(person_i, object_j)` pairs
     jointly using spatial, kinematic, hand-contact, and track-continuity cues.
"""

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

try:
    from scipy.optimize import linear_sum_assignment
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False


HAND_STATE_DIM = 8   # [l_grip, r_grip, l_pinch, r_pinch, l_contact, r_contact, hand_iou, palm_orient]
DEPTH_3D_DIM   = 4   # [hand_z_rel, obj_z_rel, vz_closing_3d, dist_3d]
VISUAL_ROI_DIM = 32  # RoIAlign pooled visual appearance token


def _bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / (ua + 1e-6))


# ══════════════════════════════════════════════════════════════
# 1. 8-State Constant-Acceleration Kalman Filter + Hungarian Tracker
# ══════════════════════════════════════════════════════════════
class _KalmanBoxState:
    """Single-target 8D constant-acceleration Kalman state: [cx, cy, w, h, vx, vy, ax, ay]."""
    def __init__(self, bbox: np.ndarray, track_id: int):
        self.track_id = track_id
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        w = max(float(bbox[2] - bbox[0]), 4.0)
        h = max(float(bbox[3] - bbox[1]), 4.0)

        self.x = np.array([cx, cy, w, h, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([16.0, 16.0, 25.0, 25.0, 100.0, 100.0, 200.0, 200.0])

        # Transition matrix F (dt = 1 frame)
        self.F = np.eye(8, dtype=np.float64)
        self.F[0, 4] = 1.0; self.F[1, 5] = 1.0
        self.F[0, 6] = 0.5; self.F[1, 7] = 0.5
        self.F[4, 6] = 1.0; self.F[5, 7] = 1.0

        self.H = np.zeros((4, 8), dtype=np.float64)
        self.H[0, 0] = 1.0; self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0; self.H[3, 3] = 1.0

        self.Q = np.diag([2.0, 2.0, 2.0, 2.0, 8.0, 8.0, 16.0, 16.0])
        self.R = np.diag([9.0, 9.0, 16.0, 16.0])
        self.age = 0
        self.hits = 1

    def predict(self) -> np.ndarray:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.x[2] = max(self.x[2], 4.0)
        self.x[3] = max(self.x[3], 4.0)
        self.age += 1
        return self.bbox()

    def update(self, bbox: np.ndarray):
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        w = max(float(bbox[2] - bbox[0]), 4.0)
        h = max(float(bbox[3] - bbox[1]), 4.0)
        z = np.array([cx, cy, w, h], dtype=np.float64)

        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(8) - K @ self.H) @ self.P
        self.x[2] = max(self.x[2], 4.0)
        self.x[3] = max(self.x[3], 4.0)
        self.age = 0
        self.hits += 1

    def bbox(self) -> np.ndarray:
        cx, cy, w, h = self.x[:4]
        return np.array([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], dtype=np.float32)

    @property
    def velocity(self) -> Tuple[float, float]:
        return float(self.x[4]), float(self.x[5])

    @property
    def acceleration(self) -> Tuple[float, float]:
        return float(self.x[6]), float(self.x[7])


class KalmanBoxTracker:
    """
    Multi-object 8-state Kalman tracker with Hungarian optimal assignment.
    Attaches `track_id`, `kalman_vel` (px/frame), and `kalman_acc` (px/frame^2)
    to every matched detection dict.
    """
    def __init__(self, iou_thresh: float = 0.20, max_dist_ratio: float = 2.0, max_age: int = 10):
        self.iou_thresh = iou_thresh
        self.max_dist_ratio = max_dist_ratio
        self.max_age = max_age
        self._next_id = 1
        self._tracks: Dict[int, _KalmanBoxState] = {}

    def reset(self):
        self._next_id = 1
        self._tracks.clear()

    def update(self, detections: List[dict]) -> List[dict]:
        tids = list(self._tracks.keys())
        pred_boxes = [self._tracks[tid].predict() for tid in tids]

        matched_pairs: List[Tuple[int, int]] = []
        unmatched_t = set(range(len(tids)))
        unmatched_d = set(range(len(detections)))

        if tids and detections:
            cost = np.full((len(tids), len(detections)), 1e6, dtype=np.float64)
            for ti, pb in enumerate(pred_boxes):
                pcx = (pb[0] + pb[2]) / 2.0
                pcy = (pb[1] + pb[3]) / 2.0
                pdiag = max(math.hypot(pb[2] - pb[0], pb[3] - pb[1]), 12.0)
                for di, det in enumerate(detections):
                    db = det["bbox"]
                    iou = _bbox_iou(pb, db)
                    dcx = (db[0] + db[2]) / 2.0
                    dcy = (db[1] + db[3]) / 2.0
                    ddiag = max(math.hypot(db[2] - db[0], db[3] - db[1]), 12.0)
                    dist_norm = math.hypot(dcx - pcx, dcy - pcy) / max(pdiag, ddiag)
                    if iou >= self.iou_thresh or dist_norm <= self.max_dist_ratio:
                        score = iou + max(0.0, 1.0 - dist_norm / self.max_dist_ratio) * 0.6
                        cost[ti, di] = 10.0 - score

            if _HAS_SCIPY:
                r_ind, c_ind = linear_sum_assignment(cost)
                for ti, di in zip(r_ind, c_ind):
                    if cost[ti, di] < 1e5:
                        matched_pairs.append((ti, di))
                        unmatched_t.discard(ti)
                        unmatched_d.discard(di)
            else:
                # Greedy fallback
                flat = [(cost[ti, di], ti, di) for ti in range(len(tids)) for di in range(len(detections)) if cost[ti, di] < 1e5]
                flat.sort(key=lambda t: t[0])
                for _, ti, di in flat:
                    if ti in unmatched_t and di in unmatched_d:
                        matched_pairs.append((ti, di))
                        unmatched_t.remove(ti)
                        unmatched_d.remove(di)

        for ti, di in matched_pairs:
            tid = tids[ti]
            tr = self._tracks[tid]
            tr.update(detections[di]["bbox"])
            detections[di]["track_id"] = tid
            detections[di]["kalman_bbox"] = tr.bbox()
            detections[di]["kalman_vel"] = tr.velocity
            detections[di]["kalman_acc"] = tr.acceleration

        for di in sorted(unmatched_d):
            tid = self._next_id
            self._next_id += 1
            tr = _KalmanBoxState(detections[di]["bbox"], tid)
            self._tracks[tid] = tr
            detections[di]["track_id"] = tid
            detections[di]["kalman_bbox"] = tr.bbox()
            detections[di]["kalman_vel"] = (0.0, 0.0)
            detections[di]["kalman_acc"] = (0.0, 0.0)

        for ti in unmatched_t:
            tid = tids[ti]
            if self._tracks[tid].age > self.max_age:
                del self._tracks[tid]

        return detections


# ══════════════════════════════════════════════════════════════
# 2. Hand Articulation & Contact State Analyzer (MediaPipe + CV fallback)
# ══════════════════════════════════════════════════════════════
class HandStateAnalyzer:
    """
    Produces an 8-dim hand articulation & contact descriptor:
      [l_grip_flexion, r_grip_flexion, l_pinch_close, r_pinch_close,
       l_portable_contact, r_portable_contact, hand_obj_iou, palm_forearm_cos]
    Uses MediaPipe Hands (21 landmarks) automatically if installed; otherwise
    uses a fast OpenCV palm-crop contour compactness + hand-object contact model.
    """
    def __init__(self, use_mediapipe: bool = True):
        self._mp_hands = None
        if use_mediapipe:
            try:
                import mediapipe as mp  # type: ignore
                if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
                    self._mp_hands = mp.solutions.hands.Hands(
                        static_image_mode=False,
                        max_num_hands=2,
                        min_detection_confidence=0.45,
                        min_tracking_confidence=0.45,
                    )
            except Exception:
                self._mp_hands = None

    def close(self):
        if self._mp_hands is not None:
            try:
                self._mp_hands.close()
            except Exception:
                pass
            self._mp_hands = None

    @staticmethod
    def _palm_box(hx: float, hy: float, scale: float, W: int, H: int) -> np.ndarray:
        r = max(18.0, 0.32 * scale)
        return np.array([
            max(0.0, hx - r), max(0.0, hy - r),
            min(float(W), hx + r), min(float(H), hy + r),
        ], dtype=np.float32)

    @staticmethod
    def _cv_grip_compactness(frame_bgr: Optional[np.ndarray], box: np.ndarray) -> Tuple[float, float]:
        """
        Estimate closed-fist / grip compactness & edge density inside the palm crop.
        Closed hand / holding an item has higher compactness & internal gradient energy
        than an open spread hand.
        """
        if frame_bgr is None:
            return 0.0, 0.0
        x1, y1, x2, y2 = [int(v) for v in box]
        if (x2 - x1) < 12 or (y2 - y1) < 12:
            return 0.0, 0.0
        crop = frame_bgr[y1:y2, x1:x2]
        small = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA)
        ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
        # Broad skin-tone mask in YCrCb
        skin = cv2.inRange(ycrcb, np.array([0, 130, 75], dtype=np.uint8), np.array([255, 180, 135], dtype=np.uint8))
        skin_ratio = float(np.count_nonzero(skin)) / (32.0 * 32.0)

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edge_energy = float(np.clip(np.mean(np.hypot(gx, gy)) / 85.0, 0.0, 1.0))
        # Closed grip or object-in-palm yields moderate skin + strong non-skin/edge core
        grip = float(np.clip(0.5 * (1.0 - abs(skin_ratio - 0.45)) + 0.5 * edge_energy, 0.0, 1.0))
        return grip, edge_energy

    def analyze(
        self,
        frame_bgr: Optional[np.ndarray],
        kps: np.ndarray,
        hand_pts: Dict[int, Tuple[float, float]],
        obj_bbox: Optional[np.ndarray],
        torso_scale: float,
    ) -> np.ndarray:
        out = np.zeros(HAND_STATE_DIM, dtype=np.float32)
        H, W = frame_bgr.shape[:2] if frame_bgr is not None else (480, 640)

        l_grip = r_grip = l_pinch = r_pinch = 0.0
        used_mp = False

        if self._mp_hands is not None and frame_bgr is not None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            res = self._mp_hands.process(rgb)
            if res.multi_hand_landmarks:
                used_mp = True
                for lm in res.multi_hand_landmarks:
                    pts = np.array([[p.x * W, p.y * H] for p in lm.landmark], dtype=np.float32)
                    wrist_pt = pts[0]
                    palm_size = float(np.linalg.norm(pts[9] - wrist_pt)) + 1e-5
                    # Finger tip-to-MCP curl ratio (tips: 8,12,16,20; MCPs: 5,9,13,17)
                    tip_d = np.mean([np.linalg.norm(pts[t] - wrist_pt) for t in (8, 12, 16, 20)]) / palm_size
                    flexion = float(np.clip(2.0 - tip_d, 0.0, 1.0))
                    # Thumb (4) to index (8) pinch closeness
                    pinch_d = float(np.linalg.norm(pts[4] - pts[8])) / palm_size
                    pinch = float(np.clip(1.2 - pinch_d, 0.0, 1.0))

                    # Match to closer body wrist (9=left, 10=right)
                    dl = math.hypot(wrist_pt[0] - kps[9, 0], wrist_pt[1] - kps[9, 1]) if kps[9, 2] > 0.1 else 1e9
                    dr = math.hypot(wrist_pt[0] - kps[10, 0], wrist_pt[1] - kps[10, 1]) if kps[10, 2] > 0.1 else 1e9
                    if dl <= dr:
                        l_grip, l_pinch = flexion, pinch
                    else:
                        r_grip, r_pinch = flexion, pinch

        l_box = self._palm_box(*hand_pts[9], torso_scale, W, H) if 9 in hand_pts else None
        r_box = self._palm_box(*hand_pts[10], torso_scale, W, H) if 10 in hand_pts else None

        if not used_mp:
            if l_box is not None:
                l_grip, l_pinch = self._cv_grip_compactness(frame_bgr, l_box)
            if r_box is not None:
                r_grip, r_pinch = self._cv_grip_compactness(frame_bgr, r_box)

        # 100DOH-style portable contact score & hand-object IoU
        l_contact = r_contact = max_ho_iou = 0.0
        if obj_bbox is not None:
            ocx = (obj_bbox[0] + obj_bbox[2]) / 2.0
            ocy = (obj_bbox[1] + obj_bbox[3]) / 2.0
            for side, pbox_h in ((9, l_box), (10, r_box)):
                if pbox_h is not None:
                    iou = _bbox_iou(pbox_h, obj_bbox)
                    max_ho_iou = max(max_ho_iou, iou)
                    hx, hy = hand_pts[side]
                    d_norm = math.hypot(ocx - hx, ocy - hy) / max(torso_scale, 10.0)
                    c_score = float(np.clip(max(iou * 2.5, 1.0 - d_norm / 0.85), 0.0, 1.0))
                    if side == 9:
                        l_contact = c_score
                    else:
                        r_contact = c_score

        # Forearm orientation cosine (upward/forward arm elevation)
        forearm_up = 0.0
        for el_i, wr_i in ((7, 9), (8, 10)):
            if kps[el_i, 2] > 0.15 and kps[wr_i, 2] > 0.15:
                vx = float(kps[wr_i, 0] - kps[el_i, 0])
                vy = float(kps[wr_i, 1] - kps[el_i, 1])
                n = math.hypot(vx, vy) + 1e-6
                forearm_up = max(forearm_up, float(np.clip(-vy / n, -1.0, 1.0)))

        out[:] = (l_grip, r_grip, l_pinch, r_pinch, l_contact, r_contact, max_ho_iou, forearm_up)
        return out


# ══════════════════════════════════════════════════════════════
# 3. 3D / Camera-Axis (Z) Foreshortening & Scale-Velocity Estimator
# ══════════════════════════════════════════════════════════════
class Depth3DEstimator:
    """
    Estimates 4D camera-axis (Z) features without requiring an RGB-D sensor:
      - `hand_z_rel`: forearm foreshortening relative to expected length (`0.72 * torso`),
        indicating arm extension toward/away from the camera.
      - `obj_z_rel`: inverse log apparent object size relative to torso scale.
      - `vz_closing_3d`: rate of change of object apparent scale `d(log sqrt(area))/dt`
        (> 0 = object flying TOWARD camera/person, < 0 = thrown AWAY into depth!).
      - `dist_3d`: full 3D Euclidean distance `sqrt(dx^2 + dy^2 + dz^2)` between
        the active hand and object.
    """
    @staticmethod
    def compute(
        kps: np.ndarray,
        hand_pts: Dict[int, Tuple[float, float]],
        obj_bbox: Optional[np.ndarray],
        torso_scale: float,
        prev_obj_scale: Optional[float] = None,
    ) -> Tuple[np.ndarray, Optional[float]]:
        out = np.zeros(DEPTH_3D_DIM, dtype=np.float32)
        expected_forearm = 0.72 * torso_scale

        # Forearm foreshortening -> Z extension of dominant arm
        hand_z = 0.0
        for el_i, wr_i in ((7, 9), (8, 10)):
            if kps[el_i, 2] > 0.20 and kps[wr_i, 2] > 0.20:
                len_2d = math.hypot(float(kps[wr_i, 0] - kps[el_i, 0]), float(kps[wr_i, 1] - kps[el_i, 1]))
                ratio = min(1.0, len_2d / max(expected_forearm, 1e-4))
                # cos(theta) = ratio -> z_ext = sin(theta) = sqrt(1 - ratio^2)
                z_ext = math.sqrt(max(0.0, 1.0 - ratio * ratio))
                if abs(z_ext) > abs(hand_z):
                    hand_z = z_ext

        if obj_bbox is None:
            out[0] = float(hand_z)
            out[3] = 4.0
            return out, None

        ow = max(float(obj_bbox[2] - obj_bbox[0]), 2.0)
        oh = max(float(obj_bbox[3] - obj_bbox[1]), 2.0)
        obj_app_scale = math.sqrt(ow * oh) / max(torso_scale, 10.0)
        # Larger apparent scale -> closer to camera (smaller Z)
        obj_z = float(np.clip(-math.log(max(obj_app_scale, 0.03) / 0.25) * 0.45, -2.5, 2.5))

        vz_closing = 0.0
        if prev_obj_scale is not None and prev_obj_scale > 1e-4:
            # Positive when object grows larger in frame (approaching camera/catcher)
            vz_closing = float(np.clip(math.log(obj_app_scale / prev_obj_scale) * 3.0, -2.5, 2.5))

        ocx = (obj_bbox[0] + obj_bbox[2]) / 2.0
        ocy = (obj_bbox[1] + obj_bbox[3]) / 2.0
        d2 = 4.0
        for hx, hy in hand_pts.values():
            d2 = min(d2, math.hypot(ocx - hx, ocy - hy) / max(torso_scale, 10.0))
        dz = obj_z - hand_z
        dist_3d = float(min(5.0, math.hypot(d2, dz * 0.5)))

        out[:] = (float(hand_z), obj_z, vz_closing, dist_3d)
        return out, obj_app_scale


# ══════════════════════════════════════════════════════════════
# 4. Learned + Geometric Pairwise <Person, Object> Scorer
# ══════════════════════════════════════════════════════════════
class PairwiseInteractionScorer(nn.Module):
    """
    Scores all `(person_i, object_j)` candidate pairs in multi-person / multi-object
    scenes using 8 pairwise relational features (hand proximity, palm IoU, velocity
    alignment, area ratio, detector confidence, and track continuity).
    Initialized with calibrated physics weights so it works immediately out-of-the-box
    and can also be fine-tuned end-to-end.
    """
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(8, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        self._init_calibrated_weights()
        # Preallocated reusable feature buffers (zero per-frame tensor alloc)
        self._feat_cpu_buf = torch.zeros((32, 8), dtype=torch.float32)
        self._feat_dev_buf: Optional[torch.Tensor] = None

    def _init_calibrated_weights(self):
        with torch.no_grad():
            self.mlp[0].weight.zero_()
            self.mlp[0].bias.zero_()
            for i in range(8):
                self.mlp[0].weight[i, i] = 1.0
            self.mlp[2].weight.zero_()
            # Feature weights: [-hand_dist, hand_iou, track_match, det_conf, vel_coupled, interior, area_ok, closing]
            w = torch.tensor([-2.2, 2.0, 1.4, 0.9, 0.6, 0.8, 0.5, 0.5], dtype=torch.float32)
            self.mlp[2].weight[0, :8] = w
            self.mlp[2].bias.fill_(0.5)

    @torch.no_grad()
    def select_best(
        self,
        person: dict,
        objects: List[dict],
        hand_pts: Dict[int, Tuple[float, float]],
        preferred_obj_id: Optional[int] = None,
        max_dist_ratio: float = 1.15,
    ) -> Optional[dict]:
        if not objects:
            return None

        px1, py1, px2, py2 = person["bbox"]
        pw = max(float(px2 - px1), 1.0)
        ph = max(float(py2 - py1), 1.0)
        p_area = pw * ph
        p_vel = person.get("kalman_vel", (0.0, 0.0))

        anchors = list(hand_pts.values())
        kps = person.get("kps")
        if kps is not None:
            for idx in (9, 10):
                if float(kps[idx, 2]) > 0.10:
                    anchors.append((float(kps[idx, 0]), float(kps[idx, 1])))

        feats = []
        valid_objs = []
        for o in objects:
            ob = o["bbox"]
            ocx = (ob[0] + ob[2]) / 2.0
            ocy = (ob[1] + ob[3]) / 2.0
            if anchors:
                d_px = min(math.hypot(ocx - ax, ocy - ay) for ax, ay in anchors)
            else:
                d_px = math.hypot(ocx - (px1 + px2) / 2.0, ocy - (py1 + py2) / 2.0)

            d_norm = d_px / pw
            is_pref = 1.0 if (preferred_obj_id is not None and o.get("track_id") == preferred_obj_id) else 0.0
            inside = 1.0 if (px1 <= ocx <= px2 and py1 <= ocy <= py2) else 0.0
            if d_norm > max_dist_ratio * (1.6 if is_pref > 0.5 else 1.0) and inside < 0.5:
                continue

            # Hand box IoU
            ho_iou = 0.0
            for ax, ay in anchors[:2]:
                r = max(18.0, 0.22 * pw)
                hbox = np.array([ax - r, ay - r, ax + r, ay + r], dtype=np.float32)
                ho_iou = max(ho_iou, _bbox_iou(hbox, ob))

            ovel = o.get("kalman_vel", (0.0, 0.0))
            rel_v = math.hypot(ovel[0] - p_vel[0], ovel[1] - p_vel[1]) / max(pw, 1.0)
            vel_coupled = float(max(0.0, 1.0 - rel_v * 4.0))
            closing = float(np.clip(rel_v * 2.0, 0.0, 1.0))
            ratio = ((ob[2] - ob[0]) * (ob[3] - ob[1])) / max(p_area, 1.0)
            area_ok = 1.0 if 0.0018 <= ratio <= 0.45 else 0.2

            feats.append([
                float(min(d_norm, 3.0)),
                float(ho_iou),
                is_pref,
                float(o.get("conf", 0.2)),
                vel_coupled,
                inside,
                area_ok,
                closing,
            ])
            valid_objs.append(o)

        if not valid_objs:
            return None

        n = len(valid_objs)
        if n > self._feat_cpu_buf.shape[0]:
            self._feat_cpu_buf = torch.zeros((n, 8), dtype=torch.float32)
            self._feat_dev_buf = None
        for i, row in enumerate(feats):
            for j in range(8):
                self._feat_cpu_buf[i, j] = row[j]

        dev = next(self.parameters()).device
        if dev.type == "cpu":
            x = self._feat_cpu_buf[:n]
        else:
            if self._feat_dev_buf is None or self._feat_dev_buf.device != dev or self._feat_dev_buf.shape[0] < n:
                self._feat_dev_buf = torch.empty_like(self._feat_cpu_buf, device=dev)
            self._feat_dev_buf[:n].copy_(self._feat_cpu_buf[:n], non_blocking=True)
            x = self._feat_dev_buf[:n]

        scores = self.mlp(x).squeeze(-1).cpu().numpy()
        best_idx = int(np.argmax(scores))
        return valid_objs[best_idx]
