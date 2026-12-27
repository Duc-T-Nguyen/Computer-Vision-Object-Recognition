"""
hoi_ui.py
=========
Interactive OpenCV dashboard for live & offline HOI inference:
  - Clickable bottom toolbar: START/RESUME, PAUSE, SWITCH MODEL, ROI ON/OFF, RESET, QUIT
  - Right-hand Model Info & Telemetry side panel (architecture, params, backend,
    pose/det weights, device, imgsz, checkpoint, latency, tracked IDs, object
    label, object-in-window bar, and class probability bars).
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from hoi_model import COLORS, DEFAULT_OPEN_VOCAB_PROMPTS, HOI_CLASSES, HOIResult, SKELETON_EDGES, NUM_KP


# Built-in perception model presets for one-click live switching
DEFAULT_MODEL_PRESETS: List[dict] = [
    {
        "label": "YOLOv8n (Fast 2-Pass)",
        "backend_name": "ultralytics",
        "pose_model": "yolov8n-pose.pt",
        "det_model": "yolov8n.pt",
        "prompts": None,
        "imgsz": 320,
    },
    {
        "label": "True 1-Pass (Shared Neck)",
        "backend_name": "onepass",
        "pose_model": "yolov8n-pose.pt",
        "det_model": "checkpoints/onepass_obj_head.pt",
        "prompts": None,
        "imgsz": 320,
    },
    {
        "label": "YOLO-World v2 (Open-Vocab)",
        "backend_name": "ultralytics",
        "pose_model": "yolov8n-pose.pt",
        "det_model": "yolov8s-worldv2.pt",
        "prompts": list(DEFAULT_OPEN_VOCAB_PROMPTS),
        "imgsz": 320,
    },
    {
        "label": "YOLO11s (Accurate 2-Pass)",
        "backend_name": "ultralytics",
        "pose_model": "yolo11s-pose.pt",
        "det_model": "yolo11s.pt",
        "prompts": None,
        "imgsz": 320,
    },
]


@dataclass
class UIButton:
    key: str
    label: str
    x1: int
    y1: int
    x2: int
    y2: int
    bg: Tuple[int, int, int]
    bg_hover: Tuple[int, int, int]

    def contains(self, x: int, y: int) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


class InteractiveHOIWindow:
    """
    Mouse-interactive OpenCV window with clickable buttons and a live model info
    & telemetry side panel.
    """
    SIDE_W = 285
    BAR_H = 58

    def __init__(
        self,
        window_name: str = "HOI Interactive Studio",
        presets: Optional[List[dict]] = None,
        start_running: bool = True,
    ):
        self.window_name = window_name
        self.presets = list(presets) if presets else [dict(p) for p in DEFAULT_MODEL_PRESETS]
        self.preset_idx = 0
        self.running = start_running
        self.started_once = start_running
        self.should_quit = False
        self.status_msg: Optional[str] = None
        self.status_ttl: int = 0

        self._buttons: List[UIButton] = []
        self._hover_xy: Tuple[int, int] = (-1, -1)
        self._pending_actions: List[str] = []
        self._window_ready = False

    def ensure_initial_preset(
        self,
        pose_model: str,
        det_model: str,
        prompts: Optional[List[str]] = None,
        imgsz: int = 320,
        backend_name: str = "ultralytics",
    ):
        """Ensure the CLI-configured model is preset 0 and selected."""
        for i, p in enumerate(self.presets):
            p_bname = p.get("backend_name", "ultralytics")
            if p_bname == backend_name and p["pose_model"] == pose_model and (
                p["det_model"] == det_model or backend_name == "onepass"
            ):
                if prompts is not None:
                    p["prompts"] = list(prompts)
                p["imgsz"] = imgsz
                self.preset_idx = i
                return
        custom = {
            "label": f"Custom ({backend_name}:{det_model})",
            "backend_name": backend_name,
            "pose_model": pose_model,
            "det_model": det_model,
            "prompts": list(prompts) if prompts else None,
            "imgsz": imgsz,
        }
        self.presets.insert(0, custom)
        self.preset_idx = 0

    def current_preset(self) -> dict:
        return self.presets[self.preset_idx % len(self.presets)]

    def next_preset(self) -> dict:
        self.preset_idx = (self.preset_idx + 1) % len(self.presets)
        return self.current_preset()

    def set_status(self, msg: str, frames: int = 45):
        self.status_msg = msg
        self.status_ttl = frames

    def _on_mouse(self, event, x, y, flags, param):
        self._hover_xy = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            for btn in self._buttons:
                if btn.contains(x, y):
                    self._pending_actions.append(btn.key)
                    break

    def attach(self):
        if self._window_ready:
            return
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self._on_mouse)
        self._window_ready = True

    def pop_actions(self) -> List[str]:
        acts = list(self._pending_actions)
        self._pending_actions.clear()
        return acts

    def _draw_video_overlay(self, frame: np.ndarray, result: Optional[HOIResult]) -> np.ndarray:
        out = frame.copy()
        H, W = out.shape[:2]

        if result is not None:
            cls = result.hoi_class
            color = COLORS.get(cls, (180, 180, 180))

            # Optional subtle dashed ROI indicator
            if result.roi_bbox is not None:
                rx1, ry1, rx2, ry2 = result.roi_bbox.astype(int)
                cv2.rectangle(out, (rx1, ry1), (rx2, ry2), (75, 75, 95), 1, cv2.LINE_AA)

            # Object bbox + class label
            if result.ball_bbox is not None:
                x1, y1, x2, y2 = result.ball_bbox.astype(int)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(W, x2), min(H, y2)
                if x2 > x1 and y2 > y1:
                    cv2.rectangle(out, (x1, y1), (x2, y2), COLORS["ball"], 2)
                    tag = result.object_label or "object"
                    if result.object_track_id is not None:
                        tag = f"{tag} #{result.object_track_id}"
                    cv2.putText(out, tag, (x1, max(y1 - 6, 14)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.52, COLORS["ball"], 2, cv2.LINE_AA)

            # Person bbox + HOI label
            if result.person_bbox is not None:
                x1, y1, x2, y2 = result.person_bbox.astype(int)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(W, x2), min(H, y2)
                if x2 > x1 and y2 > y1:
                    cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
                    bg_y = max(y1 - 24, 0)
                    cv2.rectangle(out, (x1, bg_y), (x2, bg_y + 22), color, -1)
                    pid = f"#{result.person_track_id} " if result.person_track_id is not None else ""
                    cv2.putText(out, f"person {pid}[{cls}]", (x1 + 4, bg_y + 15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)

            # Skeleton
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

        # Paused / status pill banner over top-left of video
        if not self.running:
            ov = out.copy()
            cv2.rectangle(ov, (0, 0), (W, H), (10, 10, 14), -1)
            cv2.addWeighted(ov, 0.35, out, 0.65, 0, out)
            lbl = "PAUSED - Click RESUME" if self.started_once else "READY - Click START"
            cv2.rectangle(out, (14, 14), (275, 48), (35, 110, 185), -1)
            cv2.putText(out, lbl, (24, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.56,
                        (255, 255, 255), 2, cv2.LINE_AA)

        if self.status_msg and self.status_ttl > 0:
            self.status_ttl -= 1
            cv2.rectangle(out, (14, H - 40), (min(W - 14, 14 + len(self.status_msg) * 9 + 24), H - 10),
                          (40, 40, 55), -1)
            cv2.putText(out, self.status_msg, (24, H - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (130, 235, 255), 1, cv2.LINE_AA)
        return out

    def _draw_side_panel(
        self,
        H: int,
        result: Optional[HOIResult],
        info: dict,
        fps: float,
    ) -> np.ndarray:
        panel = np.full((H, self.SIDE_W, 3), (22, 24, 30), dtype=np.uint8)
        cv2.line(panel, (0, 0), (0, H), (55, 60, 72), 1)

        y = 26
        cls = result.hoi_class if result is not None else "no_interaction"
        conf = result.confidence if result is not None else 0.0
        cls_color = COLORS.get(cls, (180, 180, 180))

        # Status badge + Active Prediction
        state_txt = "RUNNING" if self.running else ("PAUSED" if self.started_once else "STOPPED")
        state_col = (55, 175, 85) if self.running else (45, 150, 220)
        cv2.rectangle(panel, (12, 8), (108, 30), state_col, -1)
        cv2.putText(panel, state_txt, (20, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(panel, f"{fps:4.1f} FPS | {info.get('latency_ms', 0.0):4.0f}ms",
                    (116, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (195, 200, 210), 1, cv2.LINE_AA)

        y = 60
        cv2.putText(panel, cls.replace("_", " ").upper(), (12, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.80, cls_color, 2, cv2.LINE_AA)
        cv2.putText(panel, f"Confidence: {conf:.0%}", (12, y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 205, 215), 1, cv2.LINE_AA)

        # Class score bars
        y += 38
        scores = result.scores if (result is not None and result.scores) else {c: 0.0 for c in HOI_CLASSES}
        for c in HOI_CLASSES:
            v = float(scores.get(c, 0.0))
            bar_w = int(v * (self.SIDE_W - 28))
            cv2.rectangle(panel, (12, y), (self.SIDE_W - 14, y + 16), (36, 39, 48), -1)
            cv2.rectangle(panel, (12, y), (12 + bar_w, y + 16), COLORS.get(c, (120, 120, 120)), -1)
            cv2.putText(panel, f"{c:<15} {v:4.2f}", (16, y + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (240, 240, 245), 1, cv2.LINE_AA)
            y += 22

        # Divider: Model Info
        y += 8
        cv2.line(panel, (12, y), (self.SIDE_W - 12, y), (55, 60, 72), 1)
        y += 18
        cv2.putText(panel, "MODEL INFO", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (130, 210, 255), 1, cv2.LINE_AA)
        y += 18

        preset_lbl = self.current_preset()["label"]
        vid_flag = " +AsyncVid" if info.get("video_stream") else ""
        pmode = info.get("parallel_mode", "")
        rows = [
            ("Preset", preset_lbl),
            ("Backend", f"{info.get('backend_name', 'ultralytics')}{vid_flag}"),
            ("Pose", info.get("pose_model", "-")),
            ("Detector", info.get("det_model", "-")),
            ("HOI Head", f"{info.get('hoi_arch', 'hybrid').upper()} ({info.get('hoi_params', 0)/1000:.1f}K)"),
            ("Checkpoint", info.get("checkpoint", "untrained")),
            ("Window", f"T={info.get('seq_len', 10)}  F={info.get('feat_dim', 125)}"),
            ("Runtime", f"{info.get('device', 'cpu')} ({pmode}) | sz={info.get('imgsz', 320)} | ROI={'ON' if info.get('roi_crop', True) else 'OFF'}"),
        ]
        if info.get("prompts"):
            p_str = ", ".join(info["prompts"][:4]) + ("..." if len(info["prompts"]) > 4 else "")
            rows.append(("Prompts", p_str))

        for k, val in rows:
            if y > H - 68:
                break
            txt = f"{k}: {val}"
            if len(txt) > 35:
                txt = txt[:32] + "..."
            cv2.putText(panel, txt, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.39,
                        (210, 215, 225), 1, cv2.LINE_AA)
            y += 17

        # Live Tracking Telemetry
        if y < H - 46:
            y += 4
            cv2.line(panel, (12, y), (self.SIDE_W - 12, y), (55, 60, 72), 1)
            y += 18
            pid = f"#{result.person_track_id}" if (result and result.person_track_id is not None) else "none"
            oid = f"#{result.object_track_id}" if (result and result.object_track_id is not None) else "none"
            olbl = info.get("obj_label") or "-"
            cv2.putText(panel, f"Track: P={pid}  Obj={oid} ({olbl[:10]})", (12, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.39, (195, 225, 195), 1, cv2.LINE_AA)
            y += 18
            vis_r = float(info.get("obj_vis_ratio", 0.0))
            cv2.putText(panel, f"Obj in window: {vis_r:.0%}", (12, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 190, 205), 1, cv2.LINE_AA)
            bw = int(vis_r * (self.SIDE_W - 140))
            cv2.rectangle(panel, (126, y - 10), (self.SIDE_W - 14, y + 2), (38, 42, 52), -1)
            cv2.rectangle(panel, (126, y - 10), (126 + bw, y + 2), (0, 185, 240), -1)

        return panel

    def _draw_bottom_bar(self, total_w: int, top_y: int, roi_on: bool) -> np.ndarray:
        bar = np.full((self.BAR_H, total_w, 3), (18, 20, 25), dtype=np.uint8)
        cv2.line(bar, (0, 0), (total_w, 0), (60, 66, 80), 1)

        start_lbl = "PAUSE" if self.running else ("RESUME" if self.started_once else "START")
        start_bg = (35, 130, 195) if self.running else (45, 160, 75)
        start_hv = (50, 155, 225) if self.running else (60, 190, 95)

        specs = [
            ("toggle_run", start_lbl, start_bg, start_hv),
            ("switch_model", "SWITCH MODEL", (145, 85, 40), (185, 110, 55)),
            ("toggle_roi", f"ROI: {'ON' if roi_on else 'OFF'}", (75, 85, 105), (95, 110, 135)),
            ("reset", "RESET", (70, 70, 82), (95, 95, 112)),
            ("quit", "QUIT", (45, 45, 175), (60, 60, 215)),
        ]

        pad = 10
        n = len(specs)
        btn_w = (total_w - pad * (n + 1)) // n
        self._buttons = []
        hx, hy = self._hover_xy

        for i, (key, label, bg, hv) in enumerate(specs):
            x1 = pad + i * (btn_w + pad)
            x2 = x1 + btn_w
            y1, y2 = 10, self.BAR_H - 10
            btn = UIButton(key=key, label=label, x1=x1, y1=top_y + y1, x2=x2, y2=top_y + y2, bg=bg, bg_hover=hv)
            self._buttons.append(btn)

            hovered = btn.contains(hx, hy)
            fill = hv if hovered else bg
            cv2.rectangle(bar, (x1, y1), (x2, y2), fill, -1)
            cv2.rectangle(bar, (x1, y1), (x2, y2), (180, 190, 210) if hovered else (85, 92, 110), 1)

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.47, 1)
            tx = x1 + max(4, (btn_w - tw) // 2)
            ty = y1 + (y2 - y1 + th) // 2
            cv2.putText(bar, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.47,
                        (255, 255, 255), 1, cv2.LINE_AA)

        return bar

    def render(
        self,
        frame: np.ndarray,
        result: Optional[HOIResult],
        info: dict,
        fps: float = 0.0,
    ) -> np.ndarray:
        """Compose the full interactive canvas (video + side model info panel + button bar)."""
        vid = self._draw_video_overlay(frame, result)
        H, W = vid.shape[:2]
        side = self._draw_side_panel(H, result, info, fps)
        top = np.concatenate([vid, side], axis=1)
        bar = self._draw_bottom_bar(top.shape[1], top_y=H, roi_on=bool(info.get("roi_crop", True)))
        return np.concatenate([top, bar], axis=0)

    def handle_actions(
        self,
        net,
        key: int = 255,
    ) -> Optional[str]:
        """
        Process clicked buttons and keyboard shortcuts against a `OnePassHOINet`
        (or `HOIDetector`). Returns `'screenshot'` if S pressed, else None.
        """
        target_net = net.net if hasattr(net, "net") else net
        actions = self.pop_actions()

        if key == ord("q") or key == 27:
            actions.append("quit")
        elif key == ord(" "):
            actions.append("toggle_run")
        elif key == ord("m"):
            actions.append("switch_model")
        elif key == ord("r"):
            actions.append("reset")
        elif key == ord("s"):
            return "screenshot"

        for act in actions:
            if act == "quit":
                self.should_quit = True
            elif act == "toggle_run":
                self.running = not self.running
                if self.running:
                    self.started_once = True
                self.set_status("Resumed" if self.running else "Paused", frames=25)
            elif act == "toggle_roi":
                target_net.roi_crop = not target_net.roi_crop
                self.set_status(f"Wrist ROI: {'ON' if target_net.roi_crop else 'OFF'}", frames=35)
            elif act == "reset":
                target_net.reset_temporal_state()
                self.set_status("Temporal buffers & trackers reset", frames=35)
            elif act == "switch_model":
                preset = self.next_preset()
                self.set_status(f"Switching -> {preset['label']}...", frames=60)
                try:
                    target_net.switch_backend(
                        pose_model=preset["pose_model"],
                        det_model=preset["det_model"],
                        det_prompts=preset.get("prompts"),
                        imgsz=preset.get("imgsz", 320),
                        backend_name=preset.get("backend_name", "ultralytics"),
                    )
                    self.set_status(f"Active: {preset['label']}", frames=50)
                except Exception as e:
                    print(f"[UI] Model switch failed ({preset['label']}): {e}")
                    self.set_status(f"Switch failed: {preset['det_model']}", frames=65)
        return None
