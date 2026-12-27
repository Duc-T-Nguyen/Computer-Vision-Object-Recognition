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
        from `latest_p3` around `[hand, object, union]`.
        """
        if self.latest_p3 is None or (hand_box is None and obj_box is None):
            return np.zeros(self.out_dim, dtype=np.float32)

        fmap = self.latest_p3.float()  # (1, C, Hf, Wf)
        _, C, Hf, Wf = fmap.shape

        hb = hand_box if hand_box is not None else obj_box
        ob = obj_box if obj_box is not None else hand_box
        ub = np.array([
            min(hb[0], ob[0]), min(hb[1], ob[1]),
            max(hb[2], ob[2]), max(hb[3], ob[3]),
        ], dtype=np.float32)

        rois = torch.tensor([
            self._img_box_to_feat_box(hb, orig_w, orig_h, Wf, Hf),
            self._img_box_to_feat_box(ob, orig_w, orig_h, Wf, Hf),
            self._img_box_to_feat_box(ub, orig_w, orig_h, Wf, Hf),
        ], dtype=torch.float32, device=fmap.device)

        pooled = roi_align(fmap, rois, output_size=(3, 3), spatial_scale=1.0, aligned=True)  # (3, C, 3, 3)
        # Channel-group summary: mean & max across (3x3) for each of the 3 RoIs -> (3, 2, C)
        p_mean = pooled.mean(dim=(2, 3))          # (3, C)
        p_max = pooled.amax(dim=(2, 3))           # (3, C)
        raw = torch.cat([p_mean.reshape(-1), p_max.reshape(-1)], dim=0)  # 6*C
        # Adaptive average pool down to fixed `out_dim` (model-width agnostic: works for C=64, 128, 256!)
        vec = F.adaptive_avg_pool1d(raw.view(1, 1, -1), self.out_dim).view(-1)
        norm = torch.linalg.norm(vec) + 1e-6
        vec = (vec / norm).cpu().numpy().astype(np.float32)
        return vec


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
# 4. Streaming Causal Video Foundation Branch (MoViNet-style TSM)
# ══════════════════════════════════════════════════════════════
class StreamingVideoBranch(nn.Module):
    """
    MoViNet-inspired Causal Streaming Video Action Encoder using a pretrained
    MobileNetV3-Small stem/backbone augmented with a causal frame-to-frame
    Temporal Shift buffer (`1/8` channels shifted from `t-1` and `t-2`).
    Sees raw pixel motion blur and unboxed small objects directly from a
    `160x160` upper-body/hand crop, outputting a 32-dim streaming video token!
    """
    def __init__(self, out_dim: int = VISUAL_ROI_DIM, pretrained: bool = True):
        super().__init__()
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
        try:
            weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            backbone = mobilenet_v3_small(weights=weights)
        except Exception:
            backbone = mobilenet_v3_small(weights=None)

        self.stage1 = backbone.features[:4]   # -> 24 ch
        self.stage2 = backbone.features[4:9]  # -> 48 ch
        self.stage3 = backbone.features[9:]   # -> 576 ch
        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(576, out_dim),
            nn.LayerNorm(out_dim),
        )
        self._prev_s1: Optional[torch.Tensor] = None
        self._prev_s2: Optional[torch.Tensor] = None

    def reset_state(self):
        self._prev_s1 = None
        self._prev_s2 = None

    def _causal_shift(self, feat: torch.Tensor, prev: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        C = feat.shape[1]
        fold = max(1, C // 8)
        cur_cache = feat[:, :fold].detach().clone()
        if prev is not None and prev.shape == cur_cache.shape:
            shifted = feat.clone()
            shifted[:, :fold] = prev
            return shifted, cur_cache
        return feat, cur_cache

    @torch.no_grad()
    def extract_crop_token(
        self,
        frame_bgr: np.ndarray,
        roi_xyxy: Optional[np.ndarray],
        device: str = "cpu",
    ) -> np.ndarray:
        H, W = frame_bgr.shape[:2]
        if roi_xyxy is not None:
            x1 = max(0, int(roi_xyxy[0])); y1 = max(0, int(roi_xyxy[1]))
            x2 = min(W, int(roi_xyxy[2])); y2 = min(H, int(roi_xyxy[3]))
            crop = frame_bgr[y1:y2, x1:x2] if (x2 - x1) > 24 and (y2 - y1) > 24 else frame_bgr
        else:
            crop = frame_bgr

        rgb = cv2.cvtColor(cv2.resize(crop, (160, 160), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        x = (x - mean) / std

        self.eval()
        s1 = self.stage1(x)
        s1, self._prev_s1 = self._causal_shift(s1, self._prev_s1)
        s2 = self.stage2(s1)
        s2, self._prev_s2 = self._causal_shift(s2, self._prev_s2)
        s3 = self.stage3(s2)
        tok = self.proj(s3)[0]
        tok = tok / (torch.linalg.norm(tok) + 1e-6)
        return tok.cpu().numpy().astype(np.float32)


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
