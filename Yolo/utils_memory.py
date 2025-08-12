from __future__ import annotations
# utils_memory.py  -------------------------------------------------------------
import os, json, cv2, time
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm
from Yolo.memory_bank import MemoryBank
from typing import Optional, Dict
from functools import lru_cache

# ---------- Config ----------
YOLO_WEIGHTS  = "yolo11m.pt"          # or custom weights
TRACKER_CFG   = "/workspace/VideoMind/Yolo/botsort.yml"
FPS_OVERRIDE  = None                  # None = use original fps
VIS_FPS       = 2.0                   # frame extraction rate used in planner/grounder (Optional)
# -----------------------------------------------------------------------------


def build_memory_bank(video_path: str, mb_path: str):
    """Run YOLO tracking and generate mb_path(json)."""
    print(f"[MemoryBank] build → {mb_path}")

    # ① Read fps
    cap = cv2.VideoCapture(video_path) # This is a class provided by OpenCV to open video files (or camera streams). After construction, the cap object can read video frames and query various metadata.
    fps = cap.get(cv2.CAP_PROP_FPS) # Original video fps
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if FPS_OVERRIDE:
        fps = FPS_OVERRIDE

    # ② Initialize YOLO
    model = YOLO(YOLO_WEIGHTS)
    stream = model.track(
        video_path,
        tracker=TRACKER_CFG,
        persist=True,
        stream=True
    )

    # ③ Write to MemoryBank
    mb = MemoryBank(fps, total_frames)
    frame_idx = 0
    for result in tqdm(stream, desc=f"tracking {Path(video_path).name}"):
        # Each result is the current frame
        dets = []
        if result.boxes.id is not None:
            ids   = result.boxes.id.cpu().tolist()
            cls   = result.boxes.cls.cpu().tolist()
            xywhn  = result.boxes.xywhn.cpu().tolist()   # x,y,w,h (0-1)
            xyxyn  = result.boxes.xyxyn.cpu().tolist()   # norm xyxy,bbox
            for tid, c, (x, y, w, h), (x1, y1, x2, y2) in zip(ids, cls, xywhn, xyxyn):
                dets.append({
                    "id": int(tid),
                    "category": model.names[int(c)],
                    "x": float(x), "y": float(y),
                    "w": float(w), "h": float(h),
                    "bbox": [float(x1), float(y1), float(x2), float(y2)],   # optional
                })
        mb.update(frame_idx, dets)
        frame_idx += 1

    mb.finalize(frame_idx - 1)
    mb.save_json(mb_path)
    print(f"[MemoryBank] saved {mb_path}")


@lru_cache(maxsize=16)
def _load_mb(path: Path) -> "MemoryBank":
    return MemoryBank.load_json(path)


def get_mb(
    video_path: str,
    json_folder: str,
    *,
    force_rebuild: bool = False,
    use_process_cache: bool = True,
) -> "MemoryBank":
    """
    Decide whether to build MemoryBank based on the JSON file on disk.
    - Never rely on cross-process `cache` variables;
    - Ensure concurrency safety (lock file);
    - Optionally enable a small LRU in the current process to avoid frequent load_json.

    Parameters
    ----------
    video_path : str
        Original video path.
    json_folder : str
        Directory to store *.mb.json.
    force_rebuild : bool, optional
        If set to True, always rebuild (for debugging).
    use_process_cache : bool, optional
        Whether to reuse the LRU of `_load_mb` in the same process.
    """
    mb_path = Path(json_folder) / (Path(video_path).stem + ".mb.json")
    lock_path = mb_path.with_suffix(mb_path.suffix + ".lock")  # xxx.mb.json.lock

    # ------------------------------------------------------------------
    # 1) Wait for other processes to release the lock
    # ------------------------------------------------------------------
    while lock_path.exists():
        print("[MemoryBank] waiting for lock...", lock_path)
        time.sleep(1)

    # ------------------------------------------------------------------
    # 2) If the file does not exist / force rebuild, create the lock and build
    # ------------------------------------------------------------------
    if force_rebuild or not mb_path.exists():
        try:
            # Try to atomically touch the lock file, if it already exists, another process got it first
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
        except FileExistsError:
            # Another process just created the lock -> go to wait loop
            while lock_path.exists():
                print("[MemoryBank] waiting for lock...", lock_path)
                time.sleep(1)
        else:
            try:
                build_memory_bank(video_path, mb_path)
            finally:
                # Ensure the lock file is cleaned up
                try:
                    os.remove(lock_path)
                except FileNotFoundError:
                    pass

    # ------------------------------------------------------------------
    # 3) Load and return
    # ------------------------------------------------------------------
    if use_process_cache:
        return _load_mb(mb_path)
    else:
        return MemoryBank.load_json(mb_path)