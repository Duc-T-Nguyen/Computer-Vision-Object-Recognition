"""
dataset_tools.py
================
Public HOI / Action dataset downloader, importer, and pretraining helper.

Imports clips from public datasets (HMDB51 via Hugging Face or local archive,
or any local folder / CSV manifest from Charades, Kinetics, UCF101, SSv2) into
`data/<class>/pub_<source>_XXXX_frames/` so `HOIDataset` and `train_hoi_head`
use them directly alongside your webcam recordings.

Examples
--------
  # Inspect current local + public clip counts in data/:
  python3 dataset_tools.py --summary

  # Download & import HMDB51 (throw/catch/holding/no_interaction) from Hugging Face:
  python3 dataset_tools.py --dataset hmdb51 --max-per-class 35

  # Import + immediately train the HybridHOIHead on the combined dataset:
  python3 dataset_tools.py --dataset hmdb51 --max-per-class 35 --train --epochs 40

  # Import a local HMDB51 / Kinetics / Charades folder of videos:
  python3 dataset_tools.py --dataset local --src /path/to/throwing_videos --label throwing --tag kinetics

  # Import from a CSV manifest (`video_path,label` columns):
  python3 dataset_tools.py --dataset manifest --src clips.csv --tag charades
"""

import argparse
import csv
import io
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from hoi_model import (
    HOI_CLASSES,
    PERSON_CLS,
    PERSON_CONF,
    _configure_ssl_certs,
    train_hoi_head,
)

# Public HMDB51 class -> HOI_CLASSES mapping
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

# Public HMDB51 WebDataset shards on Hugging Face (train-000000..000005.tar)
HMDB51_HF_SHARDS = [
    f"https://huggingface.co/datasets/Sina272/hmdb51-v4/resolve/main/shards/train-{i:06d}.tar"
    for i in range(6)
]

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def _has_visible_person(video_path: str, yolo_pose, sample_checks: int = 4) -> bool:
    """Quick pose filter: ensure at least one sampled frame has a clear person."""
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
    """Decode a video into `out_dir/frame_0000.jpg ...` matching `data_collector.py`."""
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
    """Import all video files from `src_dir` into `data/<label>/pub_<tag>_XXXX_frames/`."""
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
    """Import clips listed in a CSV (`video_path,label`) or JSON manifest."""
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
    """
    Download HMDB51 WebDataset shards from Hugging Face using OS `curl`
    (verified macOS Keychain TLS) and extract mapped `throwing`, `catching`,
    `holding`, and `no_interaction` clips into `data/`.
    """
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

            # Group .avi and .json members by stem inside the WebDataset tar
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
    print(f"\n── Dataset Summary ({root}) ───────────────────────────")
    tot_loc = tot_pub = 0
    for cls in HOI_CLASSES:
        cdir = root / cls
        if not cdir.exists():
            print(f"  {cls:<16} local=  0  public=  0  total=  0")
            continue
        dirs = [d for d in cdir.iterdir() if d.is_dir() and d.name.endswith("_frames")]
        pub = sum(1 for d in dirs if d.name.startswith("pub_"))
        loc = len(dirs) - pub
        tot_loc += loc
        tot_pub += pub
        print(f"  {cls:<16} local={loc:>3}  public={pub:>3}  total={len(dirs):>3}")
    print(f"  {'TOTAL':<16} local={tot_loc:>3}  public={tot_pub:>3}  total={tot_loc + tot_pub:>3}")
    print("────────────────────────────────────────────────────────")


def parse_args():
    p = argparse.ArgumentParser(description="Import public action datasets for HOI training")
    p.add_argument("--summary", action="store_true", help="Show local vs public clip counts")
    p.add_argument("--dataset", choices=["hmdb51", "local", "manifest"], default=None,
                   help="Public dataset source to import")
    p.add_argument("--src", default=None, help="Source folder (for --dataset local) or CSV/JSON (for manifest)")
    p.add_argument("--label", choices=HOI_CLASSES, default=None, help="Target HOI label (for --dataset local)")
    p.add_argument("--tag", default="public", help="Short source tag for imported clip names")
    p.add_argument("--data", default="data", help="Target HOI data root (default: data/)")
    p.add_argument("--max-per-class", type=int, default=35, dest="max_per_class")
    p.add_argument("--max-shards", type=int, default=4, dest="max_shards")
    p.add_argument("--no-filter-pose", action="store_true", help="Skip YOLO person visibility filter")
    p.add_argument("--train", action="store_true", help="Immediately train HybridHOIHead after import")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--checkpoint", default="checkpoints/hoi_head.pt")
    p.add_argument("--arch", choices=["hybrid", "tcn"], default="hybrid")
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

    print_dataset_summary(args.data)

    if args.train:
        train_hoi_head(
            data_root=args.data,
            save_path=args.checkpoint,
            epochs=args.epochs,
            device=args.device,
            hoi_arch=args.arch,
            public_weight=args.public_weight,
        )
