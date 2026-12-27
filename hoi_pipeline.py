"""
hoi_pipeline.py
===============
Live webcam & training pipeline for the unified OnePassHOINet model
(frozen YOLO perception + lightweight Temporal 1D-TCN HOIHead).

Usage
-----
  # Train the temporal HOI head with clip-level validation:
  python hoi_pipeline.py --train --data data/ --epochs 40

  # Inference with a trained checkpoint:
  python hoi_pipeline.py --checkpoint checkpoints/hoi_head.pt

  # Run untrained (random weights — for pipeline testing only):
  python hoi_pipeline.py --no-checkpoint

  # CPU mode (no CUDA/MPS):
  python hoi_pipeline.py --device cpu --checkpoint checkpoints/hoi_head.pt
"""

import argparse
import os
import time
from collections import Counter, deque

import cv2
import torch

from hoi_model import (
    LatestFrameCamera,
    OnePassHOINet,
    draw_results,
    model_summary,
    train_hoi_head,
)
from hoi_ui import InteractiveHOIWindow

W, H = 640, 480


class FPSCounter:
    def __init__(self, n=30):
        self._t = deque(maxlen=n)

    def tick(self):
        self._t.append(time.monotonic())

    @property
    def fps(self):
        if len(self._t) < 2:
            return 0.0
        return (len(self._t) - 1) / (self._t[-1] - self._t[0])


def _parse_prompts(raw):
    return [s.strip() for s in raw.split(",") if s.strip()] if raw else None


def train_model(args):
    save_path = args.checkpoint or "checkpoints/hoi_head.pt"
    imgsz_val = 320 if str(args.imgsz).strip().lower() == "auto" else int(args.imgsz)
    print("[Train] Building clip-level temporal dataset from:", args.data)
    train_hoi_head(
        data_root=args.data,
        save_path=save_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        backend_name=args.backend,
        yolo_path=args.pose_model,
        yolo_det_path=args.det_model,
        det_prompts=_parse_prompts(args.prompts),
        imgsz=imgsz_val,
        hoi_arch=args.arch,
        init_weights=args.init_weights,
        public_weight=args.public_weight,
    )
    return save_path


def run_live(args):
    device = args.device
    prompts = _parse_prompts(args.prompts)
    auto_bench = args.benchmark_imgsz or str(args.imgsz).strip().lower() == "auto"
    imgsz_val = 320 if auto_bench else int(args.imgsz)
    par_pref = "auto" if args.parallel == "auto" else (args.parallel == "on")

    model = OnePassHOINet(
        backend_name=args.backend,
        yolo_pose_path=args.pose_model,
        yolo_det_path=args.det_model,
        det_prompts=prompts,
        imgsz=imgsz_val,
        hoi_arch=args.arch,
        use_video_stream=args.video_stream,
        parallel=par_pref,
        device=device,
    ).to(device)
    model_summary(model.head)

    if args.checkpoint:
        if os.path.exists(args.checkpoint):
            model.load_head(args.checkpoint)
        else:
            print(f"[Pipeline] WARNING: checkpoint not found ({args.checkpoint}) → random weights")
    model.eval()
    model._ensure_perception()
    if auto_bench:
        imgsz_val, _ = model.benchmark_imgsz(target_fps=args.target_fps)

    cam = LatestFrameCamera(camera_idx=args.camera, width=W, height=H, fps=30)
    ui = InteractiveHOIWindow(
        window_name="HOI - OnePassHOINet Studio",
        start_running=(not args.start_paused),
    )
    ui.ensure_initial_preset(args.pose_model, args.det_model, prompts=prompts, imgsz=imgsz_val, backend_name=args.backend)
    ui.attach()

    writer = None
    fps = FPSCounter()
    events = []
    fidx = 0
    last_frame = None
    last_pred = None

    print("[Pipeline] Interactive UI running — click buttons or press SPACE: pause/resume | M: switch model | R: reset | S: screenshot | Q: quit")

    try:
        while not ui.should_quit:
            ok, frame = cam.read()
            if ok and frame is not None:
                if frame.shape[:2] != (H, W):
                    frame = cv2.resize(frame, (W, H))
                last_frame = frame

            if last_frame is None:
                time.sleep(0.01)
                continue

            if ui.running and ok and frame is not None:
                fidx += 1
                last_pred = model.predict(last_frame)
                fps.tick()
                if last_pred.hoi_class != "no_interaction":
                    events.append(last_pred.hoi_class)
                    if fidx % 15 == 0:
                        sc = ", ".join(f"{c}:{v:.2f}" for c, v in last_pred.scores.items())
                        print(f"[{fidx:06d}] {last_pred.hoi_class:<16} conf={last_pred.confidence:.2f}  scores={{{sc}}}")

            canvas = ui.render(last_frame, last_pred, model.model_info(), fps.fps if ui.running else 0.0)
            if args.save and writer is None:
                ch, cw = canvas.shape[:2]
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 30, (cw, ch))
            if writer:
                writer.write(canvas)

            cv2.imshow(ui.window_name, canvas)
            key = cv2.waitKey(1 if ui.running else 25) & 0xFF
            ev = ui.handle_actions(model, key=key)
            if ev == "screenshot":
                fn = f"hoi_{fidx:06d}.jpg"
                cv2.imwrite(fn, canvas)
                ui.set_status(f"Saved {fn}", frames=35)
                print(f"[Pipeline] Screenshot → {fn}")

    finally:
        cam.release()
        model.close()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

        print(f"\n[Pipeline] Done. frames={fidx}  events={len(events)}")
        if events:
            print("[Pipeline] Interaction breakdown:")
            for lbl, n in Counter(events).most_common():
                print(f"  {lbl:<20} {n:>5} frames")


def parse_args():
    _best_device = (
        "mps" if torch.backends.mps.is_available() else
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    p = argparse.ArgumentParser(
        description="OnePassHOINet — Unified YOLO Perception + Temporal 1D-TCN HOI"
    )
    p.add_argument("--train", action="store_true",
                   help="Train the temporal HOI head before running inference")
    p.add_argument("--data", default="data/",
                   help="Data directory from data_collector.py")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=16, dest="batch_size")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--checkpoint", default=None,
                   help="Path to .pt checkpoint file")
    p.add_argument("--no-checkpoint", action="store_true",
                   help="Run with random weights (testing only)")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--backend", default="ultralytics",
                   help="Registered PerceptionBackend name (default: ultralytics)")
    p.add_argument("--pose-model", default="yolov8n-pose.pt", dest="pose_model",
                   help="Pose model weights (e.g. yolov8n-pose.pt, yolo11s-pose.pt)")
    p.add_argument("--det-model", default="yolov8n.pt", dest="det_model",
                   help="Object detector weights (e.g. yolov8n.pt, yolo11s.pt, rtdetr-l.pt, yolov8s-worldv2.pt)")
    p.add_argument("--prompts", default=None,
                   help="Comma-separated open-vocab object prompts for YOLO-World/YOLOE")
    p.add_argument("--imgsz", default="320",
                   help="Inference image size (int like 320, or 'auto' to benchmark & pick best)")
    p.add_argument("--benchmark-imgsz", action="store_true", dest="benchmark_imgsz",
                   help="Benchmark candidate imgsz values (192,256,320,416) and select optimal")
    p.add_argument("--target-fps", type=float, default=25.0, dest="target_fps",
                   help="Target FPS budget for --imgsz auto / --benchmark-imgsz (default: 25.0)")
    p.add_argument("--parallel", default="auto", choices=["auto", "on", "off"],
                   help="Thread/stream parallelism for dual perception: auto (device-aware), on, or off")
    p.add_argument("--arch", default="hybrid", choices=["hybrid", "query_hoi", "tcn"],
                   help="HOI head architecture: hybrid (4-stream TCN+GRU), query_hoi (DETR-style Query Transformer), or tcn")
    p.add_argument("--video-stream", action="store_true", dest="video_stream",
                   help="Enable causal MobileNetV3-TSM streaming video branch alongside RoIAlign")
    p.add_argument("--init-weights", default=None, dest="init_weights",
                   help="Pretrained HOI head .pt checkpoint to fine-tune from during --train")
    p.add_argument("--public-weight", type=float, default=0.65, dest="public_weight",
                   help="Sampling weight for public dataset clips (`pub_*`) relative to local clips")
    p.add_argument("--start-paused", action="store_true", dest="start_paused",
                   help="Start live UI paused until you click START")
    p.add_argument("--device", default=_best_device, choices=["cuda", "cpu", "mps"])
    p.add_argument("--save", default=None,
                   help="Save annotated output to .mp4")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.train:
        ckpt_path = train_model(args)
        if not args.checkpoint:
            args.checkpoint = ckpt_path

    if not args.no_checkpoint and args.checkpoint is None:
        print("[Pipeline] No --checkpoint given. "
              "Use --train first, or --no-checkpoint for random weights.")
        print("  Example: python hoi_pipeline.py --train --data data/ --epochs 40")
        print("  Then:    python hoi_pipeline.py --checkpoint checkpoints/hoi_head.pt")
    else:
        run_live(args)
