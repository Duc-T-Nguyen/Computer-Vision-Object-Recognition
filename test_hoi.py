"""
test_hoi.py
===========
One script that does everything:

  Step 1 — test detection immediately (no training needed):
    python test_hoi.py --live
    python test_hoi.py --folder

  Step 2 — collect labelled data:
    python data_collector.py --label throwing --clips 20
    python data_collector.py --label catching --clips 20
    python data_collector.py --label holding  --clips 15
    python data_collector.py --label no_interaction --clips 15

  Step 3 — train the HOI head:
    python test_hoi.py --train

  Step 4 — run with trained weights:
    python test_hoi.py --live   --checkpoint checkpoints/hoi_head.pt
    python test_hoi.py --folder --checkpoint checkpoints/hoi_head.pt

"""

import argparse
import glob
import os
import time
from collections import Counter, deque

import cv2
import numpy as np
import torch

from hoi_model import (
    HOIDetector, LatestFrameCamera, draw_results, train_hoi_head,
    HOI_CLASSES, HOIDataset,
)
from hoi_ui import InteractiveHOIWindow


# ─────────────────────────────────────────────────────────────
# FPS counter
# ─────────────────────────────────────────────────────────────
class FPS:
    def __init__(self, n=30):
        self._t = deque(maxlen=n)
    def tick(self):
        self._t.append(time.monotonic())
    @property
    def fps(self):
        if len(self._t) < 2: return 0.0
        return (len(self._t)-1) / (self._t[-1]-self._t[0])


# ─────────────────────────────────────────────────────────────
# Live webcam
# ─────────────────────────────────────────────────────────────
def run_live(detector, save_path=None, start_paused=False, pose_model="yolov8n-pose.pt", det_model="yolov8n.pt", det_prompts=None, imgsz=320, backend_name="ultralytics"):
    """
    Interactive live webcam UI with clickable START/PAUSE/RESUME, SWITCH MODEL,
    ROI toggle, RESET, QUIT buttons, and live Model Info side panel.
    """
    cam = LatestFrameCamera(camera_idx=0, width=640, height=480, fps=30)
    ui = InteractiveHOIWindow(window_name="HOI Live Studio", start_running=(not start_paused))
    ui.ensure_initial_preset(pose_model, det_model, prompts=det_prompts, imgsz=imgsz, backend_name=backend_name)
    ui.attach()

    writer = None
    fps    = FPS()
    events = []
    last_frame  = np.zeros((480, 640, 3), dtype=np.uint8)
    last_result = None
    fidx = 0
    print("[Live] Interactive UI running — click buttons or press SPACE: pause/resume | M: switch model | R: reset | S: screenshot | Q: quit")

    try:
        while not ui.should_quit:
            ret, frame = cam.read()
            if ret and frame is not None:
                if frame.shape[:2] != (480, 640):
                    frame = cv2.resize(frame, (640, 480))
                last_frame = frame

            if ui.running and ret and frame is not None:
                fidx += 1
                last_result = detector.predict(last_frame, debug=getattr(args, 'debug', False))
                fps.tick()
                if last_result.hoi_class != "no_interaction":
                    events.append(last_result.hoi_class)

            canvas = ui.render(last_frame, last_result, detector.model_info(), fps.fps if ui.running else 0.0)
            if save_path and writer is None:
                ch, cw = canvas.shape[:2]
                writer = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*"mp4v"), 15, (cw, ch))
            if writer:
                writer.write(canvas)

            cv2.imshow(ui.window_name, canvas)
            key = cv2.waitKey(1 if ui.running else 25) & 0xFF
            ev = ui.handle_actions(detector, key=key)
            if ev == "screenshot":
                fn = f"hoi_{fidx:06d}.jpg"
                cv2.imwrite(fn, canvas)
                ui.set_status(f"Saved {fn}", frames=35)
                print(f"[Live] Screenshot → {fn}")
    finally:
        cam.release()
        if writer: writer.release()
        cv2.destroyAllWindows()
        if hasattr(detector, "net"):
            detector.net.close()
        _print_summary(events)


# ─────────────────────────────────────────────────────────────
# Saved frames folder
# ─────────────────────────────────────────────────────────────
def run_folder(detector, folder_path=None, save_path=None):
    """
    Runs on every JPEG inside a testing_frames/frame_folder_vid_X/ folder.
    Auto-picks the most recent folder if no path given.
    Press Q to quit, SPACE to pause.
    """
    if folder_path is None:
        candidates = sorted(glob.glob("testing_frames/frame_folder_vid_*"))
        if not candidates:
            print("[Folder] No frame folders found in ./testing_frames/")
            print("[Folder] Run frames_capture.py first.")
            return
        folder_path = candidates[-1]
        print(f"[Folder] Using most recent: {folder_path}")

    jpgs = sorted(glob.glob(os.path.join(folder_path, "*.jpg")))
    if not jpgs:
        print(f"[Folder] No .jpg files in {folder_path}")
        return

    print(f"[Folder] {len(jpgs)} frames — Q to quit, SPACE to pause")

    H_fr, W_fr = cv2.imread(jpgs[0]).shape[:2]
    writer = None
    if save_path:
        writer = cv2.VideoWriter(save_path,
                                 cv2.VideoWriter_fourcc(*"mp4v"),
                                 15, (W_fr, H_fr))

    fps    = FPS()
    events = []
    paused = False

    for i, path in enumerate(jpgs):
        frame = cv2.imread(path)
        if frame is None: continue

        result    = detector.predict(frame, debug=getattr(args,'debug',False))
        fps.tick()
        annotated = draw_results(frame, result, fps.fps)

        cv2.putText(annotated,
                    f"Frame {i+1}/{len(jpgs)}  |  {os.path.basename(path)}",
                    (10, annotated.shape[0]-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1, cv2.LINE_AA)

        cv2.imshow("HOI Folder", annotated)
        if writer: writer.write(annotated)

        if result.hoi_class != "no_interaction":
            events.append(result.hoi_class)

        if (i+1) % 50 == 0:
            print(f"  Progress: {i+1}/{len(jpgs)}  "
                  f"last={result.hoi_class}  conf={result.confidence:.2f}")

        key = cv2.waitKey(1 if not paused else 0) & 0xFF
        if key == ord('q'): break
        if key == ord(' '): paused = not paused

    if writer: writer.release()
    cv2.destroyAllWindows()
    _print_summary(events)


def _print_summary(events):
    if not events: return
    total = len(events)
    print(f"\nInteraction summary ({total} active frames):")
    for cls, n in Counter(events).most_common():
        bar = "█" * int(30 * n / total)
        print(f"  {cls:<20} {n:>4}  {bar}")


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="HOI detector — test / train / live")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--live",   action="store_true", help="Live webcam")
    mode.add_argument("--folder", nargs="?", const=None, metavar="PATH",
                      help="Saved frames folder (omit for most recent)")
    mode.add_argument("--train",  action="store_true",
                      help="Train the HOI head on data/ directory")

    p.add_argument("--checkpoint", default=None,
                   help="HOI head .pt checkpoint path")
    p.add_argument("--data",       default="data/",
                   help="Data root for --train")
    p.add_argument("--epochs",     type=int,   default=30)
    p.add_argument("--batch-size", type=int,   default=8,  dest="batch_size")
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--conf",       type=float, default=0.40,
                   help="YOLO detection confidence threshold")
    p.add_argument("--backend",    default="ultralytics",
                   help="Registered PerceptionBackend name (default: ultralytics)")
    p.add_argument("--pose-model", default="yolov8n-pose.pt", dest="pose_model",
                   help="Pose model weights (e.g. yolov8n-pose.pt, yolo11s-pose.pt)")
    p.add_argument("--det-model",  default="yolov8n.pt", dest="det_model",
                   help="Object detector weights (e.g. yolov8n.pt, yolo11s.pt, rtdetr-l.pt, yolov8s-worldv2.pt)")
    p.add_argument("--prompts",    default=None,
                   help="Comma-separated open-vocab object prompts for YOLO-World/YOLOE")
    p.add_argument("--imgsz",      default="320",
                   help="Inference image size (int like 320, or 'auto' to benchmark & pick best)")
    p.add_argument("--benchmark-imgsz", action="store_true", dest="benchmark_imgsz",
                   help="Benchmark candidate imgsz values (192,256,320,416) and pick highest meeting --target-fps")
    p.add_argument("--target-fps", type=float, default=25.0, dest="target_fps",
                   help="Target FPS budget used when --imgsz auto or --benchmark-imgsz is enabled (default: 25.0)")
    p.add_argument("--parallel",   default="auto", choices=["auto", "on", "off"],
                   help="Thread/stream parallelism for dual perception: auto (device-aware), on, or off")
    p.add_argument("--arch",       default="hybrid", choices=["hybrid", "query_hoi", "tcn"],
                   help="HOI temporal head architecture: hybrid (4-stream TCN+GRU), query_hoi (DETR-style Query Transformer), or tcn")
    p.add_argument("--video-stream", action="store_true", dest="video_stream",
                   help="Enable causal MobileNetV3-TSM streaming video appearance branch alongside RoIAlign")
    p.add_argument("--init-weights", default=None, dest="init_weights",
                   help="Pretrained HOI head .pt checkpoint to fine-tune from during --train")
    p.add_argument("--public-weight", type=float, default=0.65, dest="public_weight",
                   help="Sampling weight for public dataset clips (`pub_*`) relative to local clips (1.0)")
    p.add_argument("--start-paused", action="store_true", dest="start_paused",
                   help="Open live UI paused so you can click START when ready")
    # Auto-select best device: MPS (Apple M-series) > CUDA > CPU
    _best_device = (
        "mps"  if torch.backends.mps.is_available() else
        "cuda" if torch.cuda.is_available() else
        "cpu"
    )
    p.add_argument("--device",     default=_best_device,
                   choices=["cuda", "cpu", "mps"])
    p.add_argument("--debug",  action="store_true",
                   help="Print YOLO detections every 10 frames")
    p.add_argument("--save",       default=None, help="Save annotated output .mp4")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    det_prompts = (
        [s.strip() for s in args.prompts.split(",") if s.strip()]
        if args.prompts else None
    )
    auto_bench = args.benchmark_imgsz or str(args.imgsz).strip().lower() == "auto"
    imgsz_val = 320 if auto_bench else int(args.imgsz)
    par_pref = "auto" if args.parallel == "auto" else (args.parallel == "on")

    if args.train:
        # Train only the HOI head — no detector needed
        train_hoi_head(
            data_root=args.data,
            save_path=args.checkpoint or "checkpoints/hoi_head.pt",
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=args.device,
            backend_name=args.backend,
            yolo_path=args.pose_model,
            yolo_det_path=args.det_model,
            det_prompts=det_prompts,
            imgsz=imgsz_val,
            hoi_arch=args.arch,
            init_weights=args.init_weights,
            public_weight=args.public_weight,
        )
    else:
        # Load detector (YOLO always works, HOI head optional)
        detector = HOIDetector(
            hoi_head_path=args.checkpoint,
            backend_name=args.backend,
            yolo_path=args.pose_model,
            yolo_det_path=args.det_model,
            det_prompts=det_prompts,
            imgsz=imgsz_val,
            hoi_arch=args.arch,
            use_video_stream=args.video_stream,
            parallel=par_pref,
            conf=args.conf,
            device=args.device,
        )
        if auto_bench:
            imgsz_val, _ = detector.benchmark_imgsz(target_fps=args.target_fps)

        if args.folder is not None:
            run_folder(detector, folder_path=args.folder, save_path=args.save)
        else:
            # Default = live interactive UI
            run_live(
                detector,
                save_path=args.save,
                start_paused=args.start_paused,
                pose_model=args.pose_model,
                det_model=args.det_model,
                det_prompts=det_prompts,
                imgsz=imgsz_val,
                backend_name=args.backend,
            )