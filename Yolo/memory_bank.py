# memory_bank.py
from __future__ import annotations
import json
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
import math
import numpy as np


class MemoryBank:
    """在视频多目标跟踪场景中，用于存储并检索所有对象的轨迹信息"""

    def __init__(self, fps: float, total_frames: int | None = None):
        """
        参数
        ----
        fps : float
            视频帧率，用于把 frame_idx ↔︎ time(s) 互换
        """
        self.fps = fps

        # ---------- 主存储 ----------
        self.memory_by_id: Dict[int, Dict] = {}
        self.memory_by_time: Dict[int, List[Dict]] = defaultdict(list)

        # ---------- 辅助 ----------
        self._last_pos: Dict[int, Tuple[float, float, int]] = {}  # id -> (x,y,frame)
        self.id_segments: Dict[int, List[Tuple[int, int]]] = defaultdict(list) #id_segments 最终会收集到每个对象所有的不间断出现区间
        self._active_start: Dict[int, int] = {}  # id -> segment_start_frame

        # 若做离线 ReID 合并，可把 alias -> global_id 关系写在这里
        self.alias_of: Dict[int, int] = {}

        # ---------- 全长帧数 ----------
        # 若传进来则可计算 f_n；若为 None，则不写 f_n 字段
        self.total_frames = total_frames
    # ------------------------------------------------------------
    #  更新阶段
    # ------------------------------------------------------------
    def update(self,
               frame_idx: int,
               detections: List[Dict]):
        """
        将一帧的检测结果写入 Memory Bank。

        detections 中每个元素示例：
        {
            "id": 9,                # 跟踪 ID（alias）
            "category": "car",
            "x": 0.52, "y": 0.87,   # Center 坐标 (归一化 0~1)
        }
        """
        current_ids = set()

        for det in detections:
            alias_id = int(det["id"])
            x, y = float(det["x"]), float(det["y"])
            w = float(det.get("w", 0.0))
            h = float(det.get("h", 0.0))
            bbox = det.get("bbox")  # norm xyxy if present
            cat = det["category"]

            # 若存在 alias 映射，取 global_id，否则默认为 alias 本身
            gid = self.alias_of.get(alias_id, alias_id)
            current_ids.add(gid) #物体的id

            # 1) memory_by_id 初始化
            if gid not in self.memory_by_id:
                self.memory_by_id[gid] = {
                    "category": cat,
                    "trajectory": []
                }

            # 2) 速度 & 方向
            speed, direction = None, None
            if gid in self._last_pos:
                prev_x, prev_y, prev_frame = self._last_pos[gid]
                dt = (frame_idx - prev_frame) / self.fps
                if dt > 0:
                    dx, dy = x - prev_x, y - prev_y
                    speed = float(np.hypot(dx, dy) / dt)
                    direction = float(np.arctan2(dy, dx))  # 弧度
            # 2.5) 归一化帧索引 f_n
            f_n = (frame_idx / (self.total_frames - 1)) if self.total_frames else None #-1是为了最后一帧归一化为1

            # 推入轨迹
            self.memory_by_id[gid]["trajectory"].append({
                "frame": frame_idx,
                "time": frame_idx / self.fps,
                "f_n": f_n, 
                "x": x, "y": y,
                "w": w, "h": h,
                "bbox": bbox,
                "speed": speed,
                "direction": direction
            })
            self._last_pos[gid] = (x, y, frame_idx)

            # 3) segment 起始，记录下来每一个id的起始帧
            if gid not in self._active_start:
                self._active_start[gid] = frame_idx

            # 4) 按时间存
            self.memory_by_time[frame_idx].append({
                "id": gid,
                "category": cat,
                "x": x, "y": y,
                "w": w, "h": h,
            })

        # 5) 关闭不在当前帧出现的 id 段
        vanished = set(self._active_start) - current_ids #vanished 就是那些 “上一帧还在” 但 “这一帧没了” 的 ID 列表。
        for gid in vanished:
            start = self._active_start.pop(gid) #用 pop 从 _active_start 里拿出它的 开始帧 start，并把这个键从 _active_start 中删除（意味着它不再“激活”）。
            self.id_segments[gid].append((start, frame_idx - 1)) #把一个新的区间 (start, frame_idx - 1) 添加到 self.id_segments[gid] 列表里，表示这个对象从 start 帧持续到 上一帧（frame_idx-1）这段时间。

    # 在处理完所有帧后调用，补全仍 active 的 segment 尾部
    def finalize(self, last_frame_idx: int):
        for gid, start in list(self._active_start.items()):
            self.id_segments[gid].append((start, last_frame_idx))
        self._active_start.clear()

    # ------------------------------------------------------------
    #  查询阶段
    # ------------------------------------------------------------
    def get_trajectory(self, gid: int) -> Optional[Dict]:
        """返回指定 global_id 的完整记录,直接从memory_by_id的字典中读取id对应的轨迹"""
        return self.memory_by_id.get(gid)

    def find_by_time_location(self,
                              time_s: float,
                              x: float,
                              y: float,
                              tol: float = 0.1) -> Optional[int]:
        """
        给定时间 & 位置，返回在同一帧中与 (x, y) 最接近的 global_id。
        当前仍使用方框 ±tol (归一化坐标) 先筛选候选对象，再在候选中取欧氏距离最近者。
        若没有对象落在该方框内，返回 None。
        """
        frame = int(round(time_s * self.fps))
        objs = self.memory_by_time.get(frame, [])
        best_id = None
        best_d2 = float('inf')

        for obj in objs:
            dx = obj["x"] - x
            dy = obj["y"] - y

            # 如果有 w,h，使用半宽半高 gating（扩大 1.5x 以容错）
            if "w" in obj and "h" in obj and obj["w"] > 0 and obj["h"] > 0:
                half_w = obj["w"] * 0.75  # 1.5x bbox 容差
                half_h = obj["h"] * 0.75
                if abs(dx) > half_w or abs(dy) > half_h:
                    continue
            else:
                # fallback: 固定 tol 方窗
                if abs(dx) > tol or abs(dy) > tol:
                    continue

            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
                best_id = obj["id"]

        return best_id
    # ------------------------------------------------------------
    #  I/O
    # ------------------------------------------------------------
    def save_json(self, path: str | Path):
        """将 memory_by_id + id_segments 持久化为 JSON"""
        out = {
            "fps": self.fps,
            "total_frames": self.total_frames,
            "memory_by_id": self.memory_by_id,
            "id_segments": self.id_segments,
            "memory_by_time": self.memory_by_time
        }
        Path(path).write_text(json.dumps(out, indent=2, ensure_ascii=False)) #把out的python对象转化为json并且写入到路径中
        """
        最终格式
        {
        "fps": 25.0,                  // 视频帧率
        "total_frames": 1000,         // （假设）总帧数
        "memory_by_id": {
            "9": {
            "category": "car",
            "trajectory": [
                {
                "frame": 0,
                "time": 0.0,
                "f_n": 0.0,
                "x": 0.52,
                "y": 0.87,
                "w":0.2
                "h":0.1
                "speed": null,
                "direction": null
                },
                {
                "frame": 1,
                "time": 0.04,
                "f_n": 0.001001,
                "x": 0.53,
                "y": 0.88,
                "w":0.2
                "h":0.1
                "speed": 1.2,
                "direction": 0.785
                }
                // …后面是该轨迹每一帧的记录
            ]
            },
            "14": {
            "category": "truck",
            "trajectory": [
                { "frame": 0, "time": 0.0, "f_n": 0.0, "x": 0.12, "y": 0.33, "w":0.2, "h":0.1… },
                // …
            ]
            }
            // …其它 gid …
        },
        "id_segments": {
            "9": [
            [0, 10],
            [15, 25]
            ],
            "14": [
            [0, 5]
            ]
            // …每个 gid 的出现区间列表…
        }
        }
        """
    @classmethod
    def load_json(cls, path: str | Path) -> "MemoryBank":
        """从 JSON 重建 MemoryBank（只读场景）"""
        data = json.loads(Path(path).read_text())
        mb = cls(data["fps"], data.get("total_frames")) #cls(...) 实际执行的是 构造函数 MemoryBank.__init__()（或子类的 __init__()），所以 mb 本质上是 MemoryBank（或其子类）的一个 实例对象，而不是类对象本身。
        mb.memory_by_id = {int(k): v for k, v in data["memory_by_id"].items()}
        mb.id_segments  = {int(k): v for k, v in data["id_segments"].items()}
        # ---- 关键修复：字符串键 ➜ 整数键 ----
        raw = data["memory_by_time"]
        mb.memory_by_time = defaultdict(
            list,
            {int(k): v for k, v in raw.items()}
        )
        return mb


# --------------------- Example usage ---------------------
if __name__ == "__main__":
    """
    假设你已用 model.track(..., stream=True) 获得逐帧 detections：
        detections = [
            {"id": 9, "category": "car", "x": 0.52, "y": 0.87},
            {"id": 14, "category": "truck", "x": 0.12, "y": 0.33},
            ...
        ]
    """
    fps = 25.0
    mb = MemoryBank(fps)

    # 1) 在视频读取循环里不断 update
    for frame_idx, detections in enumerate(your_detection_generator()):
        mb.update(frame_idx, detections)

    # 2) 结束后，记得 finalize把最后一帧出现的id的segment也给记录进去
    mb.finalize(last_frame_idx=frame_idx)

    # 3) 保存
    mb.save_json("memory_bank.json")

    # -------------- 查询示例 -----------------
    # (a) 按 id 查完整轨迹
    track_9 = mb.get_trajectory(9)
    if track_9:
        first_time = track_9["trajectory"][0]["time"]
        last_time  = track_9["trajectory"][-1]["time"]
        print(f"ID-9 appeared from {first_time:.2f}s to {last_time:.2f}s")

    # (b) 按时间+坐标反查 id
    gid = mb.find_by_time_location(time_s=0.34, x=0.6, y=0.0)
    print("object id at (t=0.34,x=0.6,y=0.0) →", gid)