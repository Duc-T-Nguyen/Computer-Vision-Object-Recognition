"""
zai_hoi.py
==========
Multi-Frame VLM Human-Object Interaction Teacher, Auto-Interval Labeler & Evaluator.

Overhauled from single-frame inference into a temporal VLM pipeline (`glm-4.6v-flash`):
  1. Builds a numbered 2x3 **Temporal Contact Sheet** (6 strided frames spanning
     ~0.6s–1.5s with burned-in frame numbers & timestamps) so the VLM clearly sees
     ballistic trajectory direction (distinguishing `throwing` vs `catching` vs
     `holding` vs `no_interaction`).
  2. Fixes all legacy bugs: no hardcoded API key (reads `ZAI_API_KEY` env var or
     `--api-key`), proper f-strings, safe `json.loads` parser, non-destructive
     iteration (never deletes source frames unless `--delete-processed` is set).
  3. Supports two workflows:
       - **Teacher Auto-Labeling (`--auto-label data/`)**: Generates frame-accurate
         `intervals.json` (`[{"start": s, "end": e, "label": ...}]`) inside clip
         directories for dense local model supervision.
       - **Offline Folder Evaluation (`--eval-dir testing_frames/`)**: Annotates
         video folders into `classified_and_detected_frames/`.
"""

import argparse
import base64
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from hoi_model import HOI_CLASSES


def _get_zai_client(api_key: Optional[str] = None):
    key = api_key or os.environ.get("ZAI_API_KEY")
    if not key:
        raise RuntimeError(
            "Missing ZAI API key. Export `ZAI_API_KEY=<your_key>` or pass `--api-key`."
        )
    from zai import ZaiClient
    return ZaiClient(api_key=key)


def image_ndarray_to_base64_url(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise ValueError("Failed to JPEG-encode contact sheet.")
    encoded = base64.b64encode(buf.tobytes()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def build_temporal_contact_sheet(
    frame_paths: List[Path],
    indices: List[int],
    tile_w: int = 320,
    tile_h: int = 240,
    fps: float = 30.0,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """
    Build a 2x3 numbered temporal grid from 6 strided frames so a VLM can observe
    motion direction across time (e.g. object approaching vs leaving the hand).
    Returns `(grid_bgr, orig_wh)`.
    """
    tiles = []
    orig_w, orig_h = 640, 480
    t0_idx = indices[0] if indices else 0

    for k in range(6):
        idx = indices[min(k, len(indices) - 1)]
        img = cv2.imread(str(frame_paths[idx]))
        if img is None:
            img = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        else:
            orig_h, orig_w = img.shape[:2]
            img = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)

        dt = (idx - t0_idx) / max(fps, 1.0)
        cv2.rectangle(img, (0, 0), (195, 26), (15, 15, 20), -1)
        cv2.putText(
            img, f"Panel {k+1} | F={idx} (+{dt:.2f}s)",
            (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 230, 255), 1, cv2.LINE_AA,
        )
        tiles.append(img)

    row1 = np.concatenate(tiles[:3], axis=1)
    row2 = np.concatenate(tiles[3:6], axis=1)
    grid = np.concatenate([row1, row2], axis=0)
    return grid, (orig_w, orig_h)


def _parse_vlm_json(raw_text: str) -> Optional[dict]:
    """Safely extract and parse JSON object from VLM text (stripping code fences)."""
    txt = raw_text.strip()
    txt = re.sub(r"^```(?:json)?\s*", "", txt)
    txt = re.sub(r"\s*```$", "", txt)
    m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def query_vlm_temporal_hoi(
    client,
    contact_sheet_bgr: np.ndarray,
    frame_indices: List[int],
    orig_dim: Tuple[int, int],
    vlm_model: str = "glm-4.6v-flash",
) -> Optional[dict]:
    """
    Query GLM VLM on a 6-panel temporal contact sheet to predict both the primary
    HOI class (`throwing`, `catching`, `holding`, `no_interaction`), exact active
    frame boundaries `[start_frame, end_frame]`, and normalized `[0..1000]` bboxes
    for the key frame.
    """
    data_url = image_ndarray_to_base64_url(contact_sheet_bgr)
    w, h = orig_dim
    idx_list_str = ", ".join(str(i) for i in frame_indices)

    sys_prompt = (
        "You are an expert spatio-temporal Human-Object Interaction (HOI) annotator.\n"
        "You are shown a 2x3 temporal contact sheet of 6 chronological frames "
        "(Panel 1 top-left -> Panel 6 bottom-right) from a single video clip.\n"
        "Classify the interaction strictly into ONE of: "
        '["throwing", "catching", "holding", "no_interaction"].\n'
        "- throwing: object starts in hand and is propelled/released away.\n"
        "- catching: object approaches through air and is grasped/stopped by hand.\n"
        "- holding: person continuously holds an object without releasing or catching.\n"
        "- no_interaction: empty hands (including touching face/hair with empty hands) or untouched background objects.\n"
        "Respond ONLY with valid single-line JSON matching this exact schema:\n"
        '{"hoi_class": "throwing|catching|holding|no_interaction", '
        '"start_frame": int, "end_frame": int, '
        '"human_bbox": [xmin, ymin, xmax, ymax], '
        '"object_bbox": [xmin, ymin, xmax, ymax], '
        '"interaction_vector": ["person", "verb", "object"]}\n'
        "Use [0..1000] normalized coordinates relative to a single panel for human_bbox and object_bbox "
        "(use [0,0,0,0] for object_bbox if no_interaction)."
    )
    user_prompt = (
        f"The 6 chronological panels correspond to frame indices [{idx_list_str}], "
        f"where each original frame has (width, height) = ({w}, {h}). "
        "Identify the HOI action, the active frame range [start_frame, end_frame] within this clip, "
        "and the bounding boxes on the peak interaction panel."
    )

    resp = client.chat.completions.create(
        model=vlm_model,
        messages=[
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ],
        stream=False,
    )
    content = resp.choices[0].message.content
    return _parse_vlm_json(content)


def auto_label_clips_with_vlm(
    client,
    data_root: str = "data",
    vlm_model: str = "glm-4.6v-flash",
    overwrite: bool = False,
    target_classes: Optional[List[str]] = None,
) -> int:
    """
    Use the multi-frame VLM as an offline Teacher to write frame-accurate
    `intervals.json` files inside `data/<class>/<clip_dir>/`.
    """
    root = Path(data_root)
    classes = target_classes or ["throwing", "catching"]
    labeled = 0

    for cls in classes:
        cdir = root / cls
        if not cdir.exists():
            continue
        for clip_dir in sorted(cdir.iterdir()):
            if not (clip_dir.is_dir() and clip_dir.name.endswith("_frames")):
                continue
            ipath = clip_dir / "intervals.json"
            if ipath.exists() and not overwrite:
                continue

            frames = sorted(clip_dir.glob("*.jpg"))
            N = len(frames)
            if N < 6:
                continue
            idxs = np.linspace(0, N - 1, 6).round().astype(int).tolist()
            sheet, orig_dim = build_temporal_contact_sheet(frames, idxs)
            try:
                parsed = query_vlm_temporal_hoi(client, sheet, idxs, orig_dim, vlm_model=vlm_model)
            except Exception as e:
                print(f"[VLM] Request failed on {clip_dir.name}: {e}")
                continue
            if not parsed:
                continue

            pred_cls = str(parsed.get("hoi_class", cls)).strip().lower()
            if pred_cls not in HOI_CLASSES:
                pred_cls = cls
            s = max(0, min(N - 1, int(parsed.get("start_frame", N // 4))))
            e = max(s, min(N - 1, int(parsed.get("end_frame", 3 * N // 4))))

            intervals = []
            if s > 0:
                pre = "holding" if cls == "throwing" else "no_interaction"
                intervals.append({"start": 0, "end": s - 1, "label": pre})
            intervals.append({"start": s, "end": e, "label": pred_cls})
            if e < N - 1:
                post = "no_interaction" if cls == "throwing" else "holding"
                intervals.append({"start": e + 1, "end": N - 1, "label": post})

            ipath.write_text(json.dumps(intervals, indent=2))
            labeled += 1
            print(f"  [VLM-Teacher] {clip_dir} -> {pred_cls} [{s}..{e}]")

    print(f"[VLM-Teacher] Auto-labeled {labeled} clips.")
    return labeled


def evaluate_testing_folders_with_vlm(
    client,
    eval_root: str = "testing_frames",
    out_root: str = "classified_and_detected_frames",
    window_stride: int = 6,
    vlm_model: str = "glm-4.6v-flash",
    delete_processed: bool = False,
):
    """Run multi-frame temporal VLM HOI evaluation over captured frame folders."""
    video_dirs = Path(eval_root)
    if not video_dirs.exists():
        print(f"[VLM] Directory not found: {video_dirs}")
        return

    for vid_dir in sorted(d for d in video_dirs.iterdir() if d.is_dir()):
        frames = sorted(f for f in vid_dir.iterdir() if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if not frames:
            continue
        out_dir = Path(out_root) / vid_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        N = len(frames)

        for start in range(0, N, window_stride):
            idxs = [min(N - 1, start + k * 2) for k in range(6)]
            sheet, (width, height) = build_temporal_contact_sheet(frames, idxs)
            try:
                parsed = query_vlm_temporal_hoi(client, sheet, idxs, (width, height), vlm_model=vlm_model)
            except Exception as e:
                print(f"[VLM] Call failed on {vid_dir.name}[{start}]: {e}")
                continue
            if not parsed:
                continue

            hb = parsed.get("human_bbox", [0, 0, 0, 0])
            ob = parsed.get("object_bbox", [0, 0, 0, 0])
            ivec = parsed.get("interaction_vector", ["person", parsed.get("hoi_class", "no_interaction"), "object"])
            hoi_cls = parsed.get("hoi_class", "no_interaction")

            key_idx = idxs[len(idxs) // 2]
            image = cv2.imread(str(frames[key_idx]))
            if image is None:
                continue

            if len(hb) == 4 and max(hb) > 0:
                h_tl = (round(hb[0] / 1000 * width), round(hb[1] / 1000 * height))
                h_br = (round(hb[2] / 1000 * width), round(hb[3] / 1000 * height))
                cv2.rectangle(image, h_tl, h_br, (255, 0, 0), 3)
                cv2.putText(image, f"{ivec[0]} [{hoi_cls}]", (h_tl[0], max(18, h_tl[1] - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (48, 189, 45), 2, cv2.LINE_AA)

            if len(ob) == 4 and max(ob) > 0:
                o_tl = (round(ob[0] / 1000 * width), round(ob[1] / 1000 * height))
                o_br = (round(ob[2] / 1000 * width), round(ob[3] / 1000 * height))
                cv2.rectangle(image, o_tl, o_br, (0, 0, 255), 3)
                obj_txt = str(ivec[2]) if len(ivec) >= 3 else "object"
                cv2.putText(image, obj_txt, (o_tl[0], max(18, o_tl[1] - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 180, 255), 2, cv2.LINE_AA)

            cv2.putText(image, str(tuple(ivec)), (12, height - 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (48, 189, 45), 2, cv2.LINE_AA)
            cv2.imwrite(str(out_dir / frames[key_idx].name), image)

        if delete_processed:
            for fp in list(frames):
                fp.unlink(missing_ok=True)
        print(f"[VLM] Processed {vid_dir.name} → {out_dir}")


def parse_args():
    p = argparse.ArgumentParser(description="Multi-Frame GLM VLM Teacher & HOI Evaluator")
    p.add_argument("--api-key", default=None, dest="api_key", help="ZAI API key (or set ZAI_API_KEY env var)")
    p.add_argument("--model", default="glm-4.6v-flash", help="VLM model name")
    p.add_argument("--auto-label", default=None, dest="auto_label", metavar="DATA_DIR",
                   help="Run Teacher mode: auto-generate frame-accurate intervals.json in data/")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing intervals.json")
    p.add_argument("--eval-dir", default="testing_frames", dest="eval_dir",
                   help="Evaluate captured frame folders using 6-frame temporal sheets")
    p.add_argument("--out-dir", default="classified_and_detected_frames", dest="out_dir")
    p.add_argument("--stride", type=int, default=6)
    p.add_argument("--delete-processed", action="store_true", dest="delete_processed")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    client = _get_zai_client(args.api_key)
    if args.auto_label:
        auto_label_clips_with_vlm(
            client, data_root=args.auto_label,
            vlm_model=args.model, overwrite=args.overwrite,
        )
    else:
        evaluate_testing_folders_with_vlm(
            client, eval_root=args.eval_dir, out_root=args.out_dir,
            window_stride=args.stride, vlm_model=args.model,
            delete_processed=args.delete_processed,
        )
