from __future__ import annotations
# utils_memory.py  -------------------------------------------------------------
import os, json, cv2, time
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm
from Yolo.memory_bank import MemoryBank
from typing import Optional, Dict
from functools import lru_cache

# ---------- 配置 ----------
YOLO_WEIGHTS  = "yolo11m.pt"          # 或自定义权重
TRACKER_CFG   = "bytetrack.yaml"      # 推荐 ByteTrack
FPS_OVERRIDE  = None                  # None = 读原始帧率
VIS_FPS       = 2.0                   # planner/grounder 里也用到的抽帧速率(Optional)
# -----------------------------------------------------------------------------


def build_memory_bank(video_path: str, mb_path: str):
    """跑 YOLO 跟踪并生成 mb_path(json)。"""
    print(f"[MemoryBank] build → {mb_path}")

    # ① 读取帧率
    cap = cv2.VideoCapture(video_path) #这是 OpenCV 提供的一个类，用来打开视频文件（或摄像头流）。构造后 cap 对象就能读取视频帧，也能查询各种元信息。
    fps = cap.get(cv2.CAP_PROP_FPS) #原视频的帧率
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if FPS_OVERRIDE:
        fps = FPS_OVERRIDE

    # ② 初始化 YOLO
    model = YOLO(YOLO_WEIGHTS)
    stream = model.track(
        video_path,
        tracker=TRACKER_CFG,
        persist=True,
        stream=True
    )

    # ③ 写入 MemoryBank
    mb = MemoryBank(fps, total_frames)
    frame_idx = 0
    for result in tqdm(stream, desc=f"tracking {Path(video_path).name}"):
        # 每个 result 是当前帧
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


# def get_mb(video_path: str, cache: dict[str, MemoryBank], json_folder: str) -> MemoryBank:
#     """
#     若缓存里没有 → 尝试加载 *.mb.json
#     若文件也不存在 → 在线生成
#     """
#     if video_path in cache:
#         return cache[video_path]

#     # mb_path = video_path.rsplit(".", 1)[0] + ".mb.json" #这样做的目的是：每个视频文件 foo.bar 都对应一个存它的跟踪结果的 JSON 文件 foo.mb.json。当你调用 get_mb("/path/to/video.mp4", …) 时，它会先看同目录下有没有 video.mb.json，如果没有就跑跟踪生成，然后再加载这个 .mb.json 文件。
#     mb_path = Path(json_folder) / (Path(video_path).stem + ".mb.json") # .stem返回路径最后一级（也就是文件名）去掉扩展名之后的那一部分。

#     # 并发安全：如果其它进程构建中，等它完成
#     lock_path = mb_path + ".lock"
#     while os.path.exists(lock_path): #这样，其他并发调用 get_mb 的进程在进入前面那个 while os.path.exists(lock_path): ... time.sleep(1) 循环时，会看到锁文件存在，就持续睡眠等待。一旦锁文件被删除，它们再来检查 .mb.json 是否存在——如果此时已被创建，就直接加载；如果仍未创建再竞争创建。因此既保证了只有一个进程真正跑跟踪，也保证其他进程不会抢着写同一个文件。
#         print("[MemoryBank] waiting for lock...", lock_path)
#         time.sleep(1)

#     if not os.path.isfile(mb_path):
#         # 创建锁文件
#         open(lock_path, "w").close() #open(..., "w").close() 的效果就是在文件系统上“touch” 一个空文件，它作为“我正要构建”的信号。
#         try:
#             build_memory_bank(video_path, mb_path)
#         finally:
#             os.remove(lock_path) #finally：无论构建过程中是否抛异常，这里都会执行 os.remove(lock_path)，删除锁文件，通知其他等待的进程“我已经完成”。

#     mb = MemoryBank.load_json(mb_path)
#     cache[video_path] = mb
#     return mb
# ----------------------------------------------------------------------
# 可选：进程内的极小 LRU，避免同一个脚本中重复 load_json
#      缓存 16 份够用；脚本退出后自动失效
# ----------------------------------------------------------------------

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
    根据磁盘 JSON 文件决定是否构建 MemoryBank。
    - 永远不依赖跨进程的 `cache` 变量；
    - 保证并发安全（锁文件）；
    - 可选开启当前进程内的小 LRU，避免频繁 load_json。

    Parameters
    ----------
    video_path : str
        原始视频路径。
    json_folder : str
        存放 *.mb.json 的目录。
    force_rebuild : bool, optional
        设为 True 时无条件重新构建（调试用）。
    use_process_cache : bool, optional
        同一进程内是否复用 `_load_mb` 的 LRU。
    """
    mb_path = Path(json_folder) / (Path(video_path).stem + ".mb.json")
    lock_path = mb_path.with_suffix(mb_path.suffix + ".lock")  # xxx.mb.json.lock

    # ------------------------------------------------------------------
    # 1) 等待其它进程释放锁
    # ------------------------------------------------------------------
    while lock_path.exists():
        print("[MemoryBank] waiting for lock...", lock_path)
        time.sleep(1)

    # ------------------------------------------------------------------
    # 2) 如果文件不存在 / 强制重建，则自己创建锁并构建
    # ------------------------------------------------------------------
    if force_rebuild or not mb_path.exists():
        try:
            # 尝试原子地 touch 锁文件，若已存在则被别的进程抢先
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
        except FileExistsError:
            # 别的进程刚好创建了锁 -> 转到等待循环
            while lock_path.exists():
                print("[MemoryBank] waiting for lock...", lock_path)
                time.sleep(1)
        else:
            try:
                build_memory_bank(video_path, mb_path)
            finally:
                # 确保锁文件被清理
                try:
                    os.remove(lock_path)
                except FileNotFoundError:
                    pass

    # ------------------------------------------------------------------
    # 3) 加载并返回
    # ------------------------------------------------------------------
    if use_process_cache:
        return _load_mb(mb_path)
    else:
        return MemoryBank.load_json(mb_path)