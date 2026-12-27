"""
hoi_onepass.py
==============
True One-Pass Shared-Backbone Perception, Visual `RoIAlign` Feature Pooling,
End-to-End Query-Based Spatio-Temporal HOI Transformer, Streaming Causal Video
Foundation Branch (Temporal-Shift MobileNetV3), and ONNX/CoreML Acceleration.
"""

import glob
import math
import os
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align

from hoi_kinematics import VISUAL_ROI_DIM


# ══════════════════════════════════════════════════════════════
# 1. Backbone P3 Feature Hook & Visual RoIAlign Pooler
# ══════════════════════════════════════════════════════════════
class NeckRoIVisualPooler:
    """
    Attaches a lightweight forward hook to the high-resolution `P3` neck feature
    map (layer 15, stride 8) of an Ultralytics YOLO model and pools a 32-dim
    visual appearance token via `torchvision.ops.roi_align` across:
      [dominant_hand_box, object_box, hand_object_union_box]
    Zero extra backbone compute!
    """
    def __init__(self, out_dim: int = VISUAL_ROI_DIM):
        self.out_dim = out_dim
        self.latest_p3: Optional[torch.Tensor] = None
        self.latest_p4: Optional[torch.Tensor] = None
        self._handles: list = []
        # Preallocated reusable RoI coordinate buffers (zero per-frame tensor alloc)
        self._roi_cpu_buf = torch.zeros((3, 5), dtype=torch.float32)
        self._roi_dev_buf: Optional[torch.Tensor] = None
        self._zero_token = np.zeros(out_dim, dtype=np.float32)
        self._ub_buf = np.empty(4, dtype=np.float32)

    def attach(self, ultra_model) -> None:
        self.detach()
        try:
            seq = ultra_model.model.model
            if len(seq) > 18:
                self._handles.append(
                    seq[15].register_forward_hook(self._save_p3)
                )
                self._handles.append(
                    seq[18].register_forward_hook(self._save_p4)
                )
        except Exception:
            pass

    def _save_p3(self, module, inp, out):
        if isinstance(out, torch.Tensor):
            self.latest_p3 = out.detach()

    def _save_p4(self, module, inp, out):
        if isinstance(out, torch.Tensor):
            self.latest_p4 = out.detach()

    def detach(self):
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles.clear()
        self.latest_p3 = None
        self.latest_p4 = None

    @staticmethod
    def _img_box_to_feat_box(
        box_xyxy: np.ndarray,
        orig_w: int,
        orig_h: int,
        feat_w: int,
        feat_h: int,
    ) -> List[float]:
        """Map original-frame [x1,y1,x2,y2] into letterboxed feature-map coords."""
        r = min(feat_w / max(orig_w, 1.0), feat_h / max(orig_h, 1.0))
        new_w = orig_w * r
        new_h = orig_h * r
        pad_x = (feat_w - new_w) * 0.5
        pad_y = (feat_h - new_h) * 0.5
        x1 = float(np.clip(box_xyxy[0] * r + pad_x, 0.0, feat_w - 1.0))
        y1 = float(np.clip(box_xyxy[1] * r + pad_y, 0.0, feat_h - 1.0))
        x2 = float(np.clip(box_xyxy[2] * r + pad_x, x1 + 0.5, feat_w))
        y2 = float(np.clip(box_xyxy[3] * r + pad_y, y1 + 0.5, feat_h))
        return [0.0, x1, y1, x2, y2]

    @torch.no_grad()
    def pool_visual_token(
        self,
        hand_box: Optional[np.ndarray],
        obj_box: Optional[np.ndarray],
        orig_w: int,
        orig_h: int,
    ) -> np.ndarray:
        """
        Pool a deterministic `VISUAL_ROI_DIM` (32d) visual interaction descriptor
        from `latest_p3` around `[hand, object, union]` using preallocated buffers.
        """
        if self.latest_p3 is None or (hand_box is None and obj_box is None):
            return self._zero_token.copy()

        fmap = self.latest_p3.float()  # (1, C, Hf, Wf)
        _, C, Hf, Wf = fmap.shape

        hb = hand_box if hand_box is not None else obj_box
        ob = obj_box if obj_box is not None else hand_box
        ub = self._ub_buf
        ub[0] = hb[0] if hb[0] < ob[0] else ob[0]
        ub[1] = hb[1] if hb[1] < ob[1] else ob[1]
        ub[2] = hb[2] if hb[2] > ob[2] else ob[2]
        ub[3] = hb[3] if hb[3] > ob[3] else ob[3]

        # Fill preallocated (3, 5) CPU buffer in-place
        for row_i, bx in enumerate((hb, ob, ub)):
            coords = self._img_box_to_feat_box(bx, orig_w, orig_h, Wf, Hf)
            self._roi_cpu_buf[row_i, 0] = coords[0]
            self._roi_cpu_buf[row_i, 1] = coords[1]
            self._roi_cpu_buf[row_i, 2] = coords[2]
            self._roi_cpu_buf[row_i, 3] = coords[3]
            self._roi_cpu_buf[row_i, 4] = coords[4]

        if fmap.device.type == "cpu":
            rois = self._roi_cpu_buf
        else:
            if self._roi_dev_buf is None or self._roi_dev_buf.device != fmap.device:
                self._roi_dev_buf = torch.empty((3, 5), dtype=torch.float32, device=fmap.device)
            self._roi_dev_buf.copy_(self._roi_cpu_buf, non_blocking=True)
            rois = self._roi_dev_buf

        pooled = roi_align(fmap, rois, output_size=(3, 3), spatial_scale=1.0, aligned=True)  # (3, C, 3, 3)
        p_mean = pooled.mean(dim=(2, 3))          # (3, C)
        p_max = pooled.amax(dim=(2, 3))           # (3, C)
        raw = torch.cat([p_mean.reshape(-1), p_max.reshape(-1)], dim=0)  # 6*C
        vec = F.adaptive_avg_pool1d(raw.view(1, 1, -1), self.out_dim).view(-1)
        norm = torch.linalg.norm(vec) + 1e-6
        return (vec / norm).cpu().numpy().astype(np.float32)


# ══════════════════════════════════════════════════════════════
# 2. True One-Pass Shared-Backbone Held-Object Head + Distillation
# ══════════════════════════════════════════════════════════════
class SharedNeckHeldObjectHead(nn.Module):
    """
    Lightweight anchor-free CenterNet-style held-object + hand detector head
    attached directly to the pose model's `P3` (stride 8) + upsampled `P4`
    (stride 16) neck feature maps (~48K params).
    Eliminates running a second YOLO backbone!
    Outputs on P3 grid:
      - `hm`:  (B, 2, H3, W3) center heatmaps for [0: hand, 1: held_object]
      - `wh`:  (B, 2, H3, W3) normalized box width/height on P3 grid
      - `off`: (B, 2, H3, W3) sub-pixel center offset
    """
    def __init__(self, c_p3: int = 64, c_p4: int = 128, mid_ch: int = 64):
        super().__init__()
        self.c_p3 = c_p3
        self.c_p4 = c_p4
        self.p3_proj = nn.Conv2d(c_p3, mid_ch, kernel_size=1)
        self.p4_proj = nn.Conv2d(c_p4, mid_ch, kernel_size=1)
        self.stem = nn.Sequential(
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=1, groups=mid_ch),
            nn.Conv2d(mid_ch, mid_ch, kernel_size=1),
            nn.GroupNorm(8, mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=1),
            nn.GroupNorm(8, mid_ch),
            nn.SiLU(inplace=True),
        )
        self.hm_head = nn.Conv2d(mid_ch, 2, kernel_size=1)
        self.wh_head = nn.Conv2d(mid_ch, 2, kernel_size=1)
        self.off_head = nn.Conv2d(mid_ch, 2, kernel_size=1)
        nn.init.constant_(self.hm_head.bias, -2.19)

    def forward(self, p3: torch.Tensor, p4: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p4_up = F.interpolate(self.p4_proj(p4), size=p3.shape[-2:], mode="bilinear", align_corners=False)
        x = self.stem(self.p3_proj(p3) + p4_up)
        hm = torch.sigmoid(self.hm_head(x))
        wh = F.softplus(self.wh_head(x))
        off = torch.sigmoid(self.off_head(x))
        return hm, wh, off

    @torch.no_grad()
    def decode_objects(
        self,
        p3: torch.Tensor,
        p4: torch.Tensor,
        orig_w: int,
        orig_h: int,
        conf_thresh: float = 0.20,
        topk: int = 5,
    ) -> List[dict]:
        hm, wh, off = self.forward(p3, p4)
        obj_hm = hm[0, 1]  # class 1 = class-agnostic `held_object`
        H3, W3 = obj_hm.shape

        # 3x3 local max NMS
        pooled = F.max_pool2d(obj_hm.unsqueeze(0).unsqueeze(0), kernel_size=3, stride=1, padding=1)[0, 0]
        keep = (obj_hm == pooled) & (obj_hm >= conf_thresh)
        ys, xs = torch.where(keep)
        if len(ys) == 0:
            return []

        scores = obj_hm[ys, xs]
        order = torch.argsort(scores, descending=True)[:topk]

        # Inverse letterbox mapping from P3 grid to original frame
        r = min(W3 / max(orig_w, 1.0), H3 / max(orig_h, 1.0))
        pad_x = (W3 - orig_w * r) * 0.5
        pad_y = (H3 - orig_h * r) * 0.5

        dets = []
        for idx in order:
            gy = int(ys[idx].item())
            gx = int(xs[idx].item())
            sc = float(scores[idx].item())
            cx_f = gx + float(off[0, 0, gy, gx].item())
            cy_f = gy + float(off[0, 1, gy, gx].item())
            bw_f = float(wh[0, 0, gy, gx].item())
            bh_f = float(wh[0, 1, gy, gx].item())

            cx_img = (cx_f - pad_x) / max(r, 1e-6)
            cy_img = (cy_f - pad_y) / max(r, 1e-6)
            bw_img = bw_f / max(r, 1e-6)
            bh_img = bh_f / max(r, 1e-6)
            bbox = np.array([
                max(0.0, cx_img - bw_img * 0.5),
                max(0.0, cy_img - bh_img * 0.5),
                min(float(orig_w), cx_img + bw_img * 0.5),
                min(float(orig_h), cy_img + bh_img * 0.5),
            ], dtype=np.float32)
            if (bbox[2] - bbox[0]) >= 8.0 and (bbox[3] - bbox[1]) >= 8.0:
                dets.append({
                    "bbox": bbox,
                    "conf": sc,
                    "cls": 1,
                    "label": "held_object",
                })
        return dets


def distill_shared_object_head(
    data_root: str = "data",
    pose_model_path: str = "yolov8n-pose.pt",
    teacher_det_path: str = "yolov8n.pt",
    save_path: str = "checkpoints/onepass_obj_head.pt",
    epochs: int = 8,
    max_frames: int = 800,
    imgsz: int = 320,
    device: str = "cpu",
) -> str:
    """
    Self-supervised Teacher-Student Distillation for True One-Pass Detection:
    Runs `teacher_det_path` + extrapolated hand anchors on frames from `data_root`
    to train `SharedNeckHeldObjectHead` on top of the frozen `pose_model_path`
    backbone (`P3` + `P4` neck maps). Zero manual bounding-box labeling needed!
    """
    from ultralytics import YOLO
    from hoi_model import IGNORED_COCO_CLASSES, estimate_hand_points

    jpgs = sorted(glob.glob(os.path.join(data_root, "**", "*.jpg"), recursive=True))
    if not jpgs:
        raise RuntimeError(f"No training frames found under {data_root} for one-pass distillation.")
    if len(jpgs) > max_frames:
        step = max(1, len(jpgs) // max_frames)
        jpgs = jpgs[::step][:max_frames]

    print(f"[OnePass-Distill] Distilling `{teacher_det_path}` onto `{pose_model_path}` neck across {len(jpgs)} frames...")
    pose_yolo = YOLO(pose_model_path)
    teacher_yolo = YOLO(teacher_det_path)
    pooler = NeckRoIVisualPooler()
    pooler.attach(pose_yolo)

    # Probe P3/P4 channel widths dynamically
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    pose_yolo(dummy, classes=[0], imgsz=imgsz, verbose=False, device=device)
    c_p3 = int(pooler.latest_p3.shape[1])
    c_p4 = int(pooler.latest_p4.shape[1])

    head = SharedNeckHeldObjectHead(c_p3=c_p3, c_p4=c_p4).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=1e-3)

    # Cache compact (P3, P4, target_boxes) tuples in RAM for fast multi-epoch distillation
    cached_samples = []
    for fp in jpgs:
        img = cv2.imread(fp)
        if img is None:
            continue
        H, W = img.shape[:2]
        pr = pose_yolo(img, classes=[0], conf=0.35, imgsz=imgsz, verbose=False, device=device)[0]
        p3 = pooler.latest_p3.detach().cpu().clone()
        p4 = pooler.latest_p4.detach().cpu().clone()
        dr = teacher_yolo(img, conf=0.14, imgsz=imgsz, verbose=False, device=device)[0]

        hand_boxes = []
        if pr.keypoints is not None and len(pr.keypoints.data) > 0:
            kps = pr.keypoints.data[0].cpu().numpy()
            for hx, hy in estimate_hand_points(kps).values():
                hand_boxes.append(np.array([hx - 28, hy - 28, hx + 28, hy + 28], dtype=np.float32))

        obj_boxes = []
        if dr.boxes is not None:
            for b in dr.boxes:
                cid = int(b.cls[0])
                if cid not in IGNORED_COCO_CLASSES:
                    obj_boxes.append(np.array(b.xyxy[0].tolist(), dtype=np.float32))
        cached_samples.append((p3, p4, W, H, hand_boxes, obj_boxes))

    pooler.detach()

    for ep in range(epochs):
        head.train()
        tot_loss = 0.0
        for p3, p4, W, H, h_boxes, o_boxes in cached_samples:
            p3_d = p3.to(device)
            p4_d = p4.to(device)
            _, _, H3, W3 = p3_d.shape
            r = min(W3 / max(W, 1.0), H3 / max(H, 1.0))
            pad_x = (W3 - W * r) * 0.5
            pad_y = (H3 - H * r) * 0.5

            gt_hm = torch.zeros((1, 2, H3, W3), dtype=torch.float32, device=device)
            gt_wh = torch.zeros((1, 2, H3, W3), dtype=torch.float32, device=device)
            gt_off = torch.zeros((1, 2, H3, W3), dtype=torch.float32, device=device)
            gt_mask = torch.zeros((1, 1, H3, W3), dtype=torch.float32, device=device)

            for cls_ch, blist in ((0, h_boxes), (1, o_boxes)):
                for bb in blist:
                    cx = ((bb[0] + bb[2]) * 0.5) * r + pad_x
                    cy = ((bb[1] + bb[3]) * 0.5) * r + pad_y
                    bw = max(1.0, (bb[2] - bb[0]) * r)
                    bh = max(1.0, (bb[3] - bb[1]) * r)
                    gx, gy = int(cx), int(cy)
                    if 0 <= gx < W3 and 0 <= gy < H3:
                        # Small 3x3 Gaussian splat around center
                        for dy in (-1, 0, 1):
                            for dx in (-1, 0, 1):
                                nx, ny = gx + dx, gy + dy
                                if 0 <= nx < W3 and 0 <= ny < H3:
                                    val = 1.0 if (dx == 0 and dy == 0) else 0.5
                                    gt_hm[0, cls_ch, ny, nx] = max(float(gt_hm[0, cls_ch, ny, nx]), val)
                        if cls_ch == 1:
                            gt_wh[0, 0, gy, gx] = bw
                            gt_wh[0, 1, gy, gx] = bh
                            gt_off[0, 0, gy, gx] = cx - gx
                            gt_off[0, 1, gy, gx] = cy - gy
                            gt_mask[0, 0, gy, gx] = 1.0

            hm_p, wh_p, off_p = head(p3_d, p4_d)
            loss_hm = F.binary_cross_entropy(hm_p.clamp(1e-4, 1.0 - 1e-4), gt_hm)
            n_pos = gt_mask.sum() + 1.0
            loss_wh = (F.l1_loss(wh_p, gt_wh, reduction="none") * gt_mask).sum() / n_pos * 0.1
            loss_off = (F.l1_loss(off_p, gt_off, reduction="none") * gt_mask).sum() / n_pos
            loss = loss_hm + loss_wh + loss_off

            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())

        print(f"  [OnePass-Distill] Epoch {ep+1:02d}/{epochs}  loss={tot_loss / max(len(cached_samples), 1):.4f}")

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    torch.save({"state_dict": head.state_dict(), "c_p3": c_p3, "c_p4": c_p4}, save_path)
    print(f"[OnePass-Distill] Saved single-backbone held-object head → {save_path}")
    return save_path


# ══════════════════════════════════════════════════════════════
# 3. End-to-End Query-Based Spatio-Temporal HOI Transformer (`query_hoi`)
# ══════════════════════════════════════════════════════════════
class QueryHOITransformer(nn.Module):
    """
    DETR/PViC-inspired Query-Based Spatio-Temporal HOI Transformer (`--arch query_hoi`).
    Maintains `num_queries = 6` learned `<Human, Object, Contact, Verb>` interaction
    queries that cross-attend over the causal T-frame multi-modal memory tokens
    (Pose + Spatial + 3D Kinematics + Visual RoI), predicting contact probability
    and 4-class action logits jointly.
    """
    arch_name = "query_hoi"

    def __init__(
        self,
        in_dim: int,
        d_model: int = 64,
        num_classes: int = 4,
        num_queries: int = 6,
        n_heads: int = 4,
        dropout: float = 0.30,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.d_model = d_model
        self.num_queries = num_queries

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.8),
        )
        # Causal temporal positional embedding (supports up to T=32)
        self.pos_emb = nn.Parameter(torch.randn(1, 32, d_model) * 0.02)

        # Causal self-attention encoder over time
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.temporal_enc = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)

        # Learned interaction queries decoding <contact, verb> from temporal memory
        self.queries = nn.Parameter(torch.randn(1, num_queries, d_model) * 0.05)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.q_norm = nn.LayerNorm(d_model)
        self.q_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )
        self.contact_head = nn.Linear(d_model, 1)
        self.verb_head = nn.Linear(d_model, num_classes)
        self.recency_proj = nn.Linear(d_model, num_classes)
        self.bag_attn = nn.Linear(num_classes, 1)

    def _encode_window(self, seq_feat: torch.Tensor) -> torch.Tensor:
        B, T, _ = seq_feat.shape
        pos = self.pos_emb[:, :T, :]
        x = self.in_proj(seq_feat) + pos
        # Strictly causal triangular mask so timestep t never sees t' > t
        causal_mask = torch.triu(torch.ones(T, T, device=seq_feat.device, dtype=torch.bool), diagonal=1)
        mem = self.temporal_enc(x, mask=causal_mask)  # (B, T, C)

        q = self.queries.expand(B, -1, -1)            # (B, Q, C)
        q_out, _ = self.cross_attn(q, mem, mem)
        q = self.q_ffn(self.q_norm(q + q_out))        # (B, Q, C)

        # Weight queries by their predicted contact salience + fuse causal recency token mem[:, -1]
        c_weights = F.softmax(self.contact_head(q), dim=1)   # (B, Q, 1)
        q_pooled = (q * c_weights).sum(dim=1)                # (B, C)
        logits = self.verb_head(q_pooled) + 0.35 * self.recency_proj(mem[:, -1, :])
        return logits

    def forward(self, seq_feat: torch.Tensor) -> torch.Tensor:
        if seq_feat.dim() == 4:
            B, K, T, F_dim = seq_feat.shape
            sub_logits = self._encode_window(seq_feat.reshape(B * K, T, F_dim)).reshape(B, K, -1)
            w = F.softmax(self.bag_attn(sub_logits), dim=1)
            return 0.5 * ((sub_logits * w).sum(dim=1) + sub_logits.max(dim=1).values)
        if seq_feat.dim() == 2:
            seq_feat = seq_feat.unsqueeze(1)
        return self._encode_window(seq_feat)


# ══════════════════════════════════════════════════════════════
# 4. Async Streaming Causal Video Foundation Branch (MoViNet-style TSM)
# ══════════════════════════════════════════════════════════════
class StreamingVideoBranch(nn.Module):
    """
    MoViNet-inspired Causal Streaming Video Action Encoder using a pretrained
    MobileNetV3-Small backbone augmented with causal frame-to-frame Temporal
    Shift registers (`1/8` channels shifted from `t-1`).

    Features:
      - Preallocated & reused input/normalization/shift tensors (zero per-frame alloc).
      - Non-blocking asynchronous background worker (`async_mode=True`) with a
        1-slot latest-crop inbox so the main HOI loop never blocks on MobileNetV3.
      - Device-aware placement: when main perception runs on Apple MPS, the async
        worker defaults to CPU to avoid Metal command-queue thread contention; on
        CUDA it uses its own dedicated `torch.cuda.Stream`.
    """
    INPUT_SIZE = 160

    def __init__(
        self,
        out_dim: int = VISUAL_ROI_DIM,
        pretrained: bool = True,
        async_mode: bool = True,
        device: str = "cpu",
    ):
        super().__init__()
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
        try:
            weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            backbone = mobilenet_v3_small(weights=weights)
        except Exception:
            backbone = mobilenet_v3_small(weights=None)

        self.out_dim = out_dim
        # On MPS, run the async worker on CPU to avoid MPSGraph thread contention
        dev_type = str(device).split(":")[0].lower()
        self.worker_device = "cpu" if (async_mode and dev_type == "mps") else str(device)
        self.async_mode = bool(async_mode)

        self.stage1 = backbone.features[:4]   # -> 24 ch
        self.stage2 = backbone.features[4:9]  # -> 48 ch
        self.stage3 = backbone.features[9:]   # -> 576 ch
        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(576, out_dim),
            nn.LayerNorm(out_dim),
        )
        self.register_buffer(
            "_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

        # Preallocated reusable inference buffers
        sz = self.INPUT_SIZE
        self._resized_bgr = np.empty((sz, sz, 3), dtype=np.uint8)
        self._rgb_u8 = np.empty((sz, sz, 3), dtype=np.uint8)
        self._chw_np = np.empty((1, 3, sz, sz), dtype=np.float32)
        self._in_cpu = torch.from_numpy(self._chw_np)
        self._in_dev: Optional[torch.Tensor] = None

        self._prev_s1: Optional[torch.Tensor] = None
        self._prev_s2: Optional[torch.Tensor] = None
        self._cuda_stream = (
            torch.cuda.Stream()
            if (self.worker_device.startswith("cuda") and torch.cuda.is_available())
            else None
        )

        # Async 1-slot latest-crop worker state
        self._lock = threading.Lock()
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()
        self._pending_crop: Optional[np.ndarray] = None
        self._latest_token = np.zeros(out_dim, dtype=np.float32)
        self._frames_processed = 0
        self._worker: Optional[threading.Thread] = None

        self.to(self.worker_device)
        self.eval()
        if self.async_mode:
            self._start_worker()

    def _start_worker(self):
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(
            target=self._worker_loop, name="hoi-async-video-stream", daemon=True
        )
        self._worker.start()

    def _worker_loop(self):
        while not self._stop_event.is_set():
            self._wake_event.wait(timeout=0.05)
            self._wake_event.clear()
            if self._stop_event.is_set():
                break
            with self._lock:
                crop = self._pending_crop
                self._pending_crop = None
            if crop is None:
                continue
            try:
                tok = self._infer_crop_sync(crop)
                with self._lock:
                    self._latest_token = tok
                    self._frames_processed += 1
            except Exception:
                pass

    def reset_state(self):
        with self._lock:
            self._pending_crop = None
            self._latest_token.fill(0.0)
            self._prev_s1 = None
            self._prev_s2 = None

    def close(self):
        self._stop_event.set()
        self._wake_event.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=1.0)
        self._worker = None

    @staticmethod
    def _causal_shift(feat: torch.Tensor, prev: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        C = feat.shape[1]
        fold = max(1, C // 8)
        cur_cache = feat[:, :fold].detach().clone()
        if prev is not None and prev.shape == cur_cache.shape and prev.device == feat.device:
            feat[:, :fold].copy_(prev)
        return feat, cur_cache

    def _prepare_crop(self, frame_bgr: np.ndarray, roi_xyxy: Optional[np.ndarray]) -> np.ndarray:
        H, W = frame_bgr.shape[:2]
        if roi_xyxy is not None:
            x1 = max(0, int(roi_xyxy[0])); y1 = max(0, int(roi_xyxy[1]))
            x2 = min(W, int(roi_xyxy[2])); y2 = min(H, int(roi_xyxy[3]))
            if (x2 - x1) > 24 and (y2 - y1) > 24:
                return frame_bgr[y1:y2, x1:x2]
        return frame_bgr

    @torch.no_grad()
    def _infer_crop_sync(self, crop_bgr: np.ndarray) -> np.ndarray:
        sz = self.INPUT_SIZE
        cv2.resize(crop_bgr, (sz, sz), dst=self._resized_bgr, interpolation=cv2.INTER_AREA)
        cv2.cvtColor(self._resized_bgr, cv2.COLOR_BGR2RGB, dst=self._rgb_u8)
        # Transpose HWC -> CHW & scale into preallocated float32 staging buffer
        np.multiply(self._rgb_u8.transpose(2, 0, 1), (1.0 / 255.0), out=self._chw_np[0])

        dev = self._mean.device
        if dev.type == "cpu":
            x = self._in_cpu
        else:
            if self._in_dev is None or self._in_dev.device != dev:
                self._in_dev = torch.empty_like(self._in_cpu, device=dev)
            self._in_dev.copy_(self._in_cpu, non_blocking=True)
            x = self._in_dev

        def _forward_body(inp: torch.Tensor) -> torch.Tensor:
            normed = (inp - self._mean) / self._std
            s1 = self.stage1(normed)
            s1, self._prev_s1 = self._causal_shift(s1, self._prev_s1)
            s2 = self.stage2(s1)
            s2, self._prev_s2 = self._causal_shift(s2, self._prev_s2)
            s3 = self.stage3(s2)
            tok = self.proj(s3)[0]
            return tok / (torch.linalg.norm(tok) + 1e-6)

        if self._cuda_stream is not None:
            with torch.cuda.stream(self._cuda_stream):
                tok = _forward_body(x)
            self._cuda_stream.synchronize()
        else:
            tok = _forward_body(x)
        return tok.cpu().numpy().astype(np.float32)

    def submit_async(self, frame_bgr: np.ndarray, roi_xyxy: Optional[np.ndarray]) -> None:
        """Non-blocking submission of the latest crop to the async worker (drops stale crops)."""
        crop = self._prepare_crop(frame_bgr, roi_xyxy).copy()
        with self._lock:
            self._pending_crop = crop
        self._wake_event.set()

    def get_latest_token(self) -> np.ndarray:
        """Non-blocking O(1) read of the most recent streaming video token."""
        with self._lock:
            return self._latest_token.copy()

    @torch.no_grad()
    def extract_crop_token(
        self,
        frame_bgr: np.ndarray,
        roi_xyxy: Optional[np.ndarray],
        device: Optional[str] = None,
        async_mode: Optional[bool] = None,
    ) -> np.ndarray:
        use_async = self.async_mode if async_mode is None else async_mode
        if use_async:
            if self._worker is None or not self._worker.is_alive():
                self._start_worker()
            self.submit_async(frame_bgr, roi_xyxy)
            return self.get_latest_token()
        crop = self._prepare_crop(frame_bgr, roi_xyxy)
        return self._infer_crop_sync(crop)


def export_perception_models(
    pose_model: str = "yolov8n-pose.pt",
    det_model: str = "yolov8n.pt",
    fmt: str = "onnx",
    imgsz: int = 320,
) -> Tuple[str, str]:
    """Export Ultralytics pose & object weights to ONNX or CoreML for 2–3x speedup."""
    from ultralytics import YOLO
    print(f"[Export] Exporting {pose_model} and {det_model} to format='{fmt}' (imgsz={imgsz})...")
    p_out = str(YOLO(pose_model).export(format=fmt, imgsz=imgsz, half=(fmt == "coreml")))
    d_out = str(YOLO(det_model).export(format=fmt, imgsz=imgsz, half=(fmt == "coreml")))
    print(f"[Export] Done:\n  pose → {p_out}\n  det  → {d_out}")
    return p_out, d_out
