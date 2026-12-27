"""
dataset_tools.py
================
Complete Dataset, Annotation, 100DOH Detector, & One-Pass Distillation Toolkit:

  1. Frame-Interval Action Segmentation (`intervals.json`):
       - `--auto-intervals`: Automatically segments 3s `throwing`/`catching`
         clips into pre-action (`holding`/`no_interaction`), active burst
         (`throwing`/`catching`), and post-action (`no_interaction`/`holding`)
         using kinematic change-point detection.
       - `--trim`: Interactive OpenCV frame-scrubber UI to inspect/edit exact
         `[start, end]` frame intervals per clip.
  2. 100DOH Class-Agnostic `hand` + `held_object` Detector Trainer:
       - `--train-100doh <dir>`: Converts 100DOH Pascal-VOC XML or YOLO labels
         into a 2-class (`0: hand`, `1: held_object`) dataset and fine-tunes YOLO
         into `checkpoints/hand_obj_100doh.pt`.
  3. True One-Pass Teacher-Student Distillation & Hardware Export:
       - `--distill-onepass`: Distills object detection onto the shared pose
         backbone (`P3`+`P4`) into `checkpoints/onepass_obj_head.pt`.
       - `--export onnx|coreml`: Exports pose & det models for 2–3x speedup.
  4. Public Action Dataset Importer (`--dataset hmdb51|local|manifest`).
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from hoi_model import (
    HOI_CLASSES,
    HOI_IDX,
    PERSON_CLS,
    PERSON_CONF,
    _configure_ssl_certs,
    _extract_or_load_clips,
    train_hoi_head,
)
from hoi_onepass import distill_shared_object_head, export_perception_models

HMDB51_CLASS_MAP: Dict[str, str] = {
    "throw": "throwing",
    "catch": "catching",
    "drink": "holding",
    "eat": "holding",
    "pour": "holding",
    "brush_hair": "holding",
    "smoke": "holding",
    "stand": "no_interaction",
    "walk": "no_interaction",
    "sit": "no_interaction",
    "wave": "no_interaction",
    "clap": "no_interaction",
}

HMDB51_HF_SHARDS = [
    f"https://huggingface.co/datasets/Sina272/hmdb51-v4/resolve/main/shards/train-{i:06d}.tar"
    for i in range(6)
]

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


# ══════════════════════════════════════════════════════════════
# 1. Automatic & Interactive Frame-Interval Segmentation
# ══════════════════════════════════════════════════════════════
def auto_segment_clip_intervals(
    data_root: str = "data",
    overwrite: bool = False,
    device: str = "cpu",
) -> int:
    """
    Generate dense frame-level `intervals.json` for `throwing` and `catching`
    clips so post-catch holding frames and pre-throw holding frames are labeled
    accurately instead of forcing one label onto all 90 frames.
    """
    clips = _extract_or_load_clips(data_root=data_root, device=device)
    root = Path(data_root)
    written = 0

    for c in clips:
        lbl_idx = c["label"]
        if lbl_idx not in (HOI_IDX["throwing"], HOI_IDX["catching"]):
            continue
        cls_name, cdir_name = c["clip_key"].split("__", 1)
        clip_dir = root / cls_name / cdir_name
        ipath = clip_dir / "intervals.json"
        if ipath.exists() and not overwrite:
            continue

        motion = c["motion"]
        obj_vis = c["obj_valid"]
        N = len(motion)
        if N < 8:
            continue

        # Find active peak burst (~12-18 frames around peak motion energy)
        win = min(14, max(6, N // 6))
        smooth_m = np.convolve(motion, np.ones(win, dtype=np.float32) / win, mode="same")
        peak = int(np.argmax(smooth_m))
        thresh = max(float(smooth_m.max()) * 0.42, 1e-3)

        s = peak
        while s > 0 and smooth_m[s - 1] >= thresh and (peak - s) < 14:
            s -= 1
        e = peak
        while e < N - 1 and smooth_m[e + 1] >= thresh and (e - peak) < 14:
            e += 1
        if (e - s + 1) < 6:
            s = max(0, peak - 4)
            e = min(N - 1, peak + 4)

        intervals = []
        if lbl_idx == HOI_IDX["throwing"]:
            # Pre-throw: holding if object visible, else no_interaction
            if s > 0:
                pre_lbl = "holding" if float(obj_vis[:s].mean()) >= 0.25 else "no_interaction"
                intervals.append({"start": 0, "end": s - 1, "label": pre_lbl})
            intervals.append({"start": s, "end": e, "label": "throwing"})
            if e < N - 1:
                intervals.append({"start": e + 1, "end": N - 1, "label": "no_interaction"})
        else:
            # Catching: pre-catch no_interaction -> active catch -> post-catch holding!
            if s > 0:
                intervals.append({"start": 0, "end": s - 1, "label": "no_interaction"})
            intervals.append({"start": s, "end": e, "label": "catching"})
            if e < N - 1:
                post_lbl = "holding" if float(obj_vis[e + 1:].mean()) >= 0.20 else "no_interaction"
                intervals.append({"start": e + 1, "end": N - 1, "label": post_lbl})

        ipath.write_text(json.dumps(intervals, indent=2))
        written += 1

    print(f"[Intervals] Wrote frame-accurate `intervals.json` for {written} dynamic clips.")
    return written


def interactive_trim_clips(data_root: str = "data", target_class: Optional[str] = None):
    """
    OpenCV interactive trimmer for reviewing/editing `[start, end]` action frames:
      A / D : step -1 / +1 frame       W / S : step -5 / +5 frames
      [     : set active action start  ]     : set active action end
      ENTER : save intervals.json & next clip
      N     : skip clip                Q     : quit
    """
    root = Path(data_root)
    classes = [target_class] if target_class in HOI_CLASSES else ["throwing", "catching"]
    clip_dirs: List[Tuple[str, Path]] = []
    for cls in classes:
        cdir = root / cls
        if cdir.exists():
            for d in sorted(cdir.iterdir()):
                if d.is_dir() and d.name.endswith("_frames"):
                    clip_dirs.append((cls, d))

    if not clip_dirs:
        print("[Trim] No matching clip folders found.")
        return

    win_name = "HOI Interval Trimmer ([ / ] to set bounds, ENTER to save, Q to quit)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    try:
        for cls, cdir in clip_dirs:
            jpgs = sorted(cdir.glob("*.jpg"))
            if len(jpgs) < 2:
                continue
            N = len(jpgs)
            s_idx, e_idx = max(0, N // 3), min(N - 1, 2 * N // 3)
            ipath = cdir / "intervals.json"
            if ipath.exists():
                try:
                    for seg in json.loads(ipath.read_text()):
                        if seg.get("label") == cls:
                            s_idx, e_idx = int(seg["start"]), int(seg["end"])
                            break
                except Exception:
                    pass

            cur = s_idx
            while True:
                img = cv2.imread(str(jpgs[cur]))
                if img is None:
                    img = np.zeros((480, 640, 3), dtype=np.uint8)
                H, W = img.shape[:2]
                disp = img.copy()

                # Timeline bar
                cv2.rectangle(disp, (0, H - 32), (W, H), (20, 20, 25), -1)
                sx = int(s_idx / max(N - 1, 1) * W)
                ex = int(e_idx / max(N - 1, 1) * W)
                cx = int(cur / max(N - 1, 1) * W)
                cv2.rectangle(disp, (sx, H - 24), (max(sx + 2, ex), H - 8), (0, 180, 90), -1)
                cv2.line(disp, (cx, H - 30), (cx, H - 2), (0, 220, 255), 2)

                cv2.rectangle(disp, (0, 0), (W, 56), (18, 20, 26), -1)
                cv2.putText(disp, f"{cls.upper()} | {cdir.name} | Frame {cur}/{N-1}  Active=[{s_idx}..{e_idx}]",
                            (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 240, 245), 1, cv2.LINE_AA)
                cv2.putText(disp, "A/D: -/+1 | W/S: -/+5 | [: start | ]: end | ENTER: save | N: skip | Q: quit",
                            (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (160, 210, 255), 1, cv2.LINE_AA)
                cv2.imshow(win_name, disp)

                k = cv2.waitKey(0) & 0xFF
                if k == ord("q") or k == 27:
                    return
                elif k == ord("n"):
                    break
                elif k == ord("a"):
                    cur = max(0, cur - 1)
                elif k == ord("d"):
                    cur = min(N - 1, cur + 1)
                elif k == ord("w"):
                    cur = max(0, cur - 5)
                elif k == ord("s"):
                    cur = min(N - 1, cur + 5)
                elif k == ord("["):
                    s_idx = min(cur, e_idx)
                elif k == ord("]"):
                    e_idx = max(cur, s_idx)
                elif k in (13, 10):  # ENTER
                    segs = []
                    if s_idx > 0:
                        segs.append({"start": 0, "end": s_idx - 1, "label": "holding" if cls == "throwing" else "no_interaction"})
                    segs.append({"start": s_idx, "end": e_idx, "label": cls})
                    if e_idx < N - 1:
                        segs.append({"start": e_idx + 1, "end": N - 1, "label": "no_interaction" if cls == "throwing" else "holding"})
                    ipath.write_text(json.dumps(segs, indent=2))
                    print(f"[Trim] Saved {ipath} -> [{s_idx}..{e_idx}]")
                    break
    finally:
        cv2.destroyAllWindows()


# ══════════════════════════════════════════════════════════════
# 2. 100DOH Class-Agnostic `hand` + `held_object` Detector Fine-Tuning
# ══════════════════════════════════════════════════════════════
def train_100doh_detector(
    doh_root: str,
    base_model: str = "yolov8n.pt",
    save_path: str = "checkpoints/hand_obj_100doh.pt",
    epochs: int = 20,
    imgsz: int = 320,
    device: str = "cpu",
) -> str:
    """
    Fine-tune a 2-class (`0: hand`, `1: held_object`) class-agnostic detector on
    a 100 Days of Hands (100DOH) folder (supports either YOLO-format `images/`+`labels/`
    or Pascal-VOC `JPEGImages/`+`Annotations/*.xml` with `hand`/`targetobject` tags).
    """
    from ultralytics import YOLO

    root = Path(doh_root)
    if not root.exists():
        raise FileNotFoundError(f"100DOH dataset directory not found: {root}")

    yaml_path = root / "hand_obj_100doh.yaml"
    xml_files = sorted(root.rglob("*.xml"))
    if xml_files and not (root / "labels").exists():
        # Convert Pascal-VOC 100DOH XMLs (`hand`, `targetobject` / `object`) -> YOLO txt
        print(f"[100DOH] Converting {len(xml_files)} Pascal-VOC XML annotations to YOLO format...")
        img_out = root / "yolo_100doh" / "images" / "train"
        lbl_out = root / "yolo_100doh" / "labels" / "train"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        cls_map = {"hand": 0, "targetobject": 1, "held_object": 1, "object": 1}

        for xf in xml_files:
            tree = ET.parse(xf)
            r = tree.getroot()
            fn = r.findtext("filename") or (xf.stem + ".jpg")
            sz = r.find("size")
            if sz is None:
                continue
            W = float(sz.findtext("width", "640"))
            H = float(sz.findtext("height", "480"))
            candidates = list(root.rglob(fn))
            if not candidates:
                continue
            lines = []
            for obj in r.findall("object"):
                nm = (obj.findtext("name") or "").strip().lower()
                if nm not in cls_map:
                    continue
                bb = obj.find("bndbox")
                if bb is None:
                    continue
                x1 = float(bb.findtext("xmin", "0")); y1 = float(bb.findtext("ymin", "0"))
                x2 = float(bb.findtext("xmax", "0")); y2 = float(bb.findtext("ymax", "0"))
                cx = ((x1 + x2) * 0.5) / max(W, 1.0)
                cy = ((y1 + y2) * 0.5) / max(H, 1.0)
                bw = (x2 - x1) / max(W, 1.0)
                bh = (y2 - y1) / max(H, 1.0)
                if bw > 0.005 and bh > 0.005:
                    lines.append(f"{cls_map[nm]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            if lines:
                dst_img = img_out / candidates[0].name
                if not dst_img.exists():
                    os.symlink(os.path.abspath(candidates[0]), dst_img)
                (lbl_out / (dst_img.stem + ".txt")).write_text("\n".join(lines))

        ds_base = (root / "yolo_100doh").resolve()
        yaml_path.write_text(
            f"path: {ds_base}\ntrain: images/train\nval: images/train\n"
            "names:\n  0: hand\n  1: held_object\n"
        )
    elif not yaml_path.exists():
        yaml_path.write_text(
            f"path: {root.resolve()}\ntrain: images/train\nval: images/val\n"
            "names:\n  0: hand\n  1: held_object\n"
        )

    print(f"[100DOH] Training class-agnostic hand + held_object detector from {base_model}...")
    det = YOLO(base_model)
    res = det.train(data=str(yaml_path), epochs=epochs, imgsz=imgsz, device=device, project=str(root / "runs"), name="doh")
    best_pt = Path(res.save_dir) / "weights" / "best.pt"
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    if best_pt.exists():
        shutil.copy2(best_pt, save_path)
    else:
        det.save(save_path)
    print(f"[100DOH] Saved class-agnostic hand+object detector → {save_path}")
    return save_path


# ══════════════════════════════════════════════════════════════
# 3. Public Video Importers (HMDB51, Local Folders, Manifests)
# ══════════════════════════════════════════════════════════════
def _has_visible_person(video_path: str, yolo_pose, sample_checks: int = 4) -> bool:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 30
    check_idxs = np.linspace(0, max(0, n - 1), sample_checks).astype(int)
    hits = 0
    for fi in check_idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        r = yolo_pose(frame, classes=[PERSON_CLS], conf=PERSON_CONF, imgsz=320, verbose=False)[0]
        if r.boxes is not None and len(r.boxes) > 0:
            hits += 1
            if hits >= 2:
                cap.release()
                return True
    cap.release()
    return hits >= 1


def extract_video_to_clip_dir(
    video_path: str,
    out_dir: Path,
    target_fps: float = 30.0,
    max_frames: int = 90,
    resize: Tuple[int, int] = (640, 480),
) -> int:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, int(round(src_fps / max(target_fps, 1.0))))

    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    fidx = 0
    while saved < max_frames:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if fidx % stride == 0:
            if resize is not None and (frame.shape[1], frame.shape[0]) != resize:
                frame = cv2.resize(frame, resize)
            cv2.imwrite(str(out_dir / f"frame_{saved:04d}.jpg"), frame)
            saved += 1
        fidx += 1
    cap.release()
    if saved < 10:
        shutil.rmtree(out_dir, ignore_errors=True)
        return 0
    return saved


def _next_pub_clip_id(label_dir: Path, tag: str) -> int:
    existing = list(label_dir.glob(f"pub_{tag}_*_frames"))
    return len(existing) + 1


def import_local_videos(
    src_dir: str,
    label: str,
    data_root: str = "data",
    tag: str = "custom",
    max_clips: int = 100,
    filter_pose: bool = True,
) -> int:
    if label not in HOI_CLASSES:
        raise ValueError(f"Unknown label '{label}'. Expected one of {HOI_CLASSES}")

    src = Path(src_dir)
    if not src.exists():
        raise FileNotFoundError(f"Source directory not found: {src}")

    videos = sorted(p for p in src.rglob("*") if p.suffix.lower() in VIDEO_EXTS)
    if not videos:
        print(f"[Import] No video files found in {src}")
        return 0

    yolo_pose = None
    if filter_pose:
        from ultralytics import YOLO
        yolo_pose = YOLO("yolov8n-pose.pt")

    lbl_dir = Path(data_root) / label
    lbl_dir.mkdir(parents=True, exist_ok=True)
    clip_num = _next_pub_clip_id(lbl_dir, tag)
    imported = 0

    for vp in videos:
        if imported >= max_clips:
            break
        if yolo_pose is not None and not _has_visible_person(str(vp), yolo_pose):
            continue
        out_dir = lbl_dir / f"pub_{tag}_{clip_num:04d}_frames"
        n = extract_video_to_clip_dir(str(vp), out_dir)
        if n > 0:
            imported += 1
            clip_num += 1
            print(f"  [Import] {vp.name} → {out_dir} ({n} frames)")

    print(f"[Import] Imported {imported} clips into {lbl_dir}")
    return imported


def import_from_manifest(
    manifest_path: str,
    data_root: str = "data",
    tag: str = "public",
    max_per_class: int = 50,
    filter_pose: bool = True,
) -> Dict[str, int]:
    mp = Path(manifest_path)
    if not mp.exists():
        raise FileNotFoundError(f"Manifest not found: {mp}")

    entries: List[Tuple[str, str]] = []
    if mp.suffix.lower() == ".json":
        rows = json.loads(mp.read_text())
        for r in rows:
            entries.append((str(r["video_path"]), str(r["label"])))
    else:
        with open(mp, newline="") as f:
            for row in csv.DictReader(f):
                entries.append((row["video_path"].strip(), row["label"].strip()))

    yolo_pose = None
    if filter_pose:
        from ultralytics import YOLO
        yolo_pose = YOLO("yolov8n-pose.pt")

    counts = {c: 0 for c in HOI_CLASSES}
    for vpath, raw_lbl in entries:
        lbl = raw_lbl if raw_lbl in HOI_CLASSES else HMDB51_CLASS_MAP.get(raw_lbl.lower())
        if lbl not in HOI_CLASSES or counts[lbl] >= max_per_class:
            continue
        if not os.path.exists(vpath):
            continue
        if yolo_pose is not None and not _has_visible_person(vpath, yolo_pose):
            continue
        lbl_dir = Path(data_root) / lbl
        lbl_dir.mkdir(parents=True, exist_ok=True)
        cid = _next_pub_clip_id(lbl_dir, tag)
        n = extract_video_to_clip_dir(vpath, lbl_dir / f"pub_{tag}_{cid:04d}_frames")
        if n > 0:
            counts[lbl] += 1

    print(f"[Manifest] Imported counts: {counts}")
    return counts


def download_and_import_hmdb51(
    data_root: str = "data",
    max_per_class: int = 35,
    filter_pose: bool = True,
    max_shards: int = 4,
) -> Dict[str, int]:
    _configure_ssl_certs()
    curl_bin = shutil.which("curl")
    if not curl_bin:
        raise RuntimeError("`curl` is required to download HMDB51 shards.")

    yolo_pose = None
    if filter_pose:
        from ultralytics import YOLO
        yolo_pose = YOLO("yolov8n-pose.pt")

    counts = {c: 0 for c in HOI_CLASSES}
    tmp_root = Path(tempfile.mkdtemp(prefix="hmdb51_dl_"))
    try:
        for shard_idx, url in enumerate(HMDB51_HF_SHARDS[:max_shards]):
            if all(v >= max_per_class for v in counts.values()):
                break
            tar_path = tmp_root / f"shard_{shard_idx}.tar"
            print(f"[HMDB51] Downloading shard {shard_idx+1}/{max_shards} from Hugging Face...")
            res = subprocess.run([curl_bin, "-fSL", "--retry", "2", "-o", str(tar_path), url], check=False)
            if res.returncode != 0 or not tar_path.exists():
                print(f"[HMDB51] Shard {shard_idx+1} download failed (code {res.returncode}); skipping.")
                continue

            with tarfile.open(tar_path, "r") as tf:
                by_stem: Dict[str, dict] = {}
                for m in tf.getmembers():
                    if not m.isfile():
                        continue
                    stem, ext = os.path.splitext(m.name)
                    ext = ext.lower()
                    if ext in (".avi", ".mp4", ".json"):
                        by_stem.setdefault(stem, {})[ext] = m

                for stem, parts in by_stem.items():
                    if all(v >= max_per_class for v in counts.values()):
                        break
                    if ".json" not in parts:
                        continue
                    vid_ext = ".avi" if ".avi" in parts else (".mp4" if ".mp4" in parts else None)
                    if vid_ext is None:
                        continue

                    meta_raw = tf.extractfile(parts[".json"])
                    if meta_raw is None:
                        continue
                    try:
                        meta = json.loads(meta_raw.read().decode("utf-8"))
                    except Exception:
                        continue

                    hmdb_lbl = str(meta.get("label", meta.get("class", ""))).strip().lower()
                    hoi_lbl = HMDB51_CLASS_MAP.get(hmdb_lbl)
                    if hoi_lbl is None or counts[hoi_lbl] >= max_per_class:
                        continue

                    vid_raw = tf.extractfile(parts[vid_ext])
                    if vid_raw is None:
                        continue
                    vid_tmp = tmp_root / f"{Path(stem).name}{vid_ext}"
                    vid_tmp.write_bytes(vid_raw.read())

                    if yolo_pose is not None and not _has_visible_person(str(vid_tmp), yolo_pose):
                        vid_tmp.unlink(missing_ok=True)
                        continue

                    lbl_dir = Path(data_root) / hoi_lbl
                    lbl_dir.mkdir(parents=True, exist_ok=True)
                    cid = _next_pub_clip_id(lbl_dir, "hmdb51")
                    out_dir = lbl_dir / f"pub_hmdb51_{cid:04d}_frames"
                    n = extract_video_to_clip_dir(str(vid_tmp), out_dir)
                    vid_tmp.unlink(missing_ok=True)
                    if n > 0:
                        counts[hoi_lbl] += 1
                        print(f"  [HMDB51] {hmdb_lbl} → {hoi_lbl} ({out_dir.name}, {n} frames)  totals={counts}")

            tar_path.unlink(missing_ok=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    print(f"\n[HMDB51] Finished import: {counts}")
    return counts


def print_dataset_summary(data_root: str = "data"):
    root = Path(data_root)
    print(f"\n── Dataset Summary ({root}) ────────────────────────────────────")
    tot_loc = tot_pub = tot_iv = 0
    for cls in HOI_CLASSES:
        cdir = root / cls
        if not cdir.exists():
            print(f"  {cls:<16} local=  0  public=  0  intervals=  0  total=  0")
            continue
        dirs = [d for d in cdir.iterdir() if d.is_dir() and d.name.endswith("_frames")]
        pub = sum(1 for d in dirs if d.name.startswith("pub_"))
        iv = sum(1 for d in dirs if (d / "intervals.json").exists())
        loc = len(dirs) - pub
        tot_loc += loc
        tot_pub += pub
        tot_iv += iv
        print(f"  {cls:<16} local={loc:>3}  public={pub:>3}  intervals={iv:>3}  total={len(dirs):>3}")
    print(f"  {'TOTAL':<16} local={tot_loc:>3}  public={tot_pub:>3}  intervals={tot_iv:>3}  total={tot_loc + tot_pub:>3}")
    print("──────────────────────────────────────────────────────────────────")


def parse_args():
    p = argparse.ArgumentParser(description="Dataset, Interval, 100DOH, & One-Pass Distillation Toolkit")
    p.add_argument("--summary", action="store_true", help="Show local, public, and interval-labeled clip counts")
    p.add_argument("--auto-intervals", action="store_true", dest="auto_intervals",
                   help="Auto-generate frame-accurate intervals.json for throwing/catching clips")
    p.add_argument("--overwrite-intervals", action="store_true", dest="overwrite_intervals")
    p.add_argument("--trim", action="store_true", help="Launch interactive OpenCV frame-interval trimmer UI")
    p.add_argument("--train-100doh", default=None, dest="train_100doh", metavar="DIR",
                   help="Fine-tune a class-agnostic hand + held_object detector on 100DOH directory")
    p.add_argument("--distill-onepass", action="store_true", dest="distill_onepass",
                   help="Distill held-object detection onto the single pose backbone (`checkpoints/onepass_obj_head.pt`)")
    p.add_argument("--export", choices=["onnx", "coreml"], default=None,
                   help="Export pose & det models to ONNX or CoreML for hardware acceleration")
    p.add_argument("--pose-model", default="yolov8n-pose.pt", dest="pose_model")
    p.add_argument("--det-model", default="yolov8n.pt", dest="det_model")
    p.add_argument("--dataset", choices=["hmdb51", "local", "manifest"], default=None,
                   help="Public dataset source to import")
    p.add_argument("--src", default=None, help="Source folder (for --dataset local) or CSV/JSON (for manifest)")
    p.add_argument("--label", choices=HOI_CLASSES, default=None, help="Target HOI label (for --dataset local / --trim)")
    p.add_argument("--tag", default="public", help="Short source tag for imported clip names")
    p.add_argument("--data", default="data", help="Target HOI data root (default: data/)")
    p.add_argument("--max-per-class", type=int, default=35, dest="max_per_class")
    p.add_argument("--max-shards", type=int, default=4, dest="max_shards")
    p.add_argument("--no-filter-pose", action="store_true", help="Skip YOLO person visibility filter")
    p.add_argument("--train", action="store_true", help="Train HOI head after dataset processing")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--checkpoint", default="checkpoints/hoi_head.pt")
    p.add_argument("--arch", choices=["hybrid", "query_hoi", "tcn"], default="hybrid")
    p.add_argument("--public-weight", type=float, default=0.65, dest="public_weight")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    filter_pose = not args.no_filter_pose

    if args.dataset == "hmdb51":
        download_and_import_hmdb51(
            data_root=args.data,
            max_per_class=args.max_per_class,
            filter_pose=filter_pose,
            max_shards=args.max_shards,
        )
    elif args.dataset == "local":
        if not args.src or not args.label:
            raise SystemExit("--dataset local requires --src <dir> and --label <class>")
        import_local_videos(
            src_dir=args.src, label=args.label, data_root=args.data,
            tag=args.tag, max_clips=args.max_per_class, filter_pose=filter_pose,
        )
    elif args.dataset == "manifest":
        if not args.src:
            raise SystemExit("--dataset manifest requires --src <csv_or_json>")
        import_from_manifest(
            manifest_path=args.src, data_root=args.data,
            tag=args.tag, max_per_class=args.max_per_class, filter_pose=filter_pose,
        )

    if args.auto_intervals:
        auto_segment_clip_intervals(
            data_root=args.data,
            overwrite=args.overwrite_intervals,
            device=args.device,
        )

    if args.trim:
        interactive_trim_clips(data_root=args.data, target_class=args.label)

    if args.train_100doh:
        train_100doh_detector(
            doh_root=args.train_100doh,
            base_model=args.det_model,
            epochs=min(args.epochs, 25),
            device=args.device,
        )

    if args.distill_onepass:
        distill_shared_object_head(
            data_root=args.data,
            pose_model_path=args.pose_model,
            teacher_det_path=args.det_model,
            device=args.device,
        )

    if args.export:
        export_perception_models(
            pose_model=args.pose_model,
            det_model=args.det_model,
            fmt=args.export,
        )

    print_dataset_summary(args.data)

    if args.train:
        train_hoi_head(
            data_root=args.data,
            save_path=args.checkpoint,
            epochs=args.epochs,
            device=args.device,
            yolo_path=args.pose_model,
            yolo_det_path=args.det_model,
            hoi_arch=args.arch,
            public_weight=args.public_weight,
        )
