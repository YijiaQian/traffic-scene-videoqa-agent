# memory_bank.py
from __future__ import annotations
import json
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
import math
import numpy as np


class MemoryBank:
    """Used to store and retrieve trajectory information of all objects in multi-object tracking scenarios in videos"""

    def __init__(self, fps: float, total_frames: int | None = None):
        """
        Parameters
        ----
        fps : float
            Video frame rate, used to convert between frame_idx and time(s)
        """
        self.fps = fps

        self.memory_by_id: Dict[int, Dict] = {}
        self.memory_by_time: Dict[int, List[Dict]] = defaultdict(list)

        self._last_pos: Dict[int, Tuple[float, float, int]] = {}
        self.id_segments: Dict[int, List[Tuple[int, int]]] = defaultdict(list) 
        self._active_start: Dict[int, int] = {}  # id -> segment_start_frame

        self.alias_of: Dict[int, int] = {}

        self.total_frames = total_frames
    # ------------------------------------------------------------
    #  Update phase
    # ------------------------------------------------------------
    def update(self,
               frame_idx: int,
               detections: List[Dict]):
        """
        Write the detection results of a single frame into the Memory Bank.

        Each element in detections is an example like:
        {
            "id": 9,                # tracking ID (alias)
            "category": "car",
            "x": 0.52, "y": 0.87,   # Center coordinates (normalized 0~1)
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

            gid = self.alias_of.get(alias_id, alias_id)
            current_ids.add(gid) 

            if gid not in self.memory_by_id:
                self.memory_by_id[gid] = {
                    "category": cat,
                    "trajectory": []
                }

            speed, direction = None, None
            if gid in self._last_pos:
                prev_x, prev_y, prev_frame = self._last_pos[gid]
                dt = (frame_idx - prev_frame) / self.fps
                if dt > 0:
                    dx, dy = x - prev_x, y - prev_y
                    speed = float(np.hypot(dx, dy) / dt)
                    direction = float(np.arctan2(dy, dx))  

            f_n = (frame_idx / (self.total_frames - 1)) if self.total_frames else None 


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

            if gid not in self._active_start:
                self._active_start[gid] = frame_idx

            self.memory_by_time[frame_idx].append({
                "id": gid,
                "category": cat,
                "x": x, "y": y,
                "w": w, "h": h,
            })

        vanished = set(self._active_start) - current_ids 
        for gid in vanished:
            start = self._active_start.pop(gid)
            self.id_segments[gid].append((start, frame_idx - 1)) 

    def finalize(self, last_frame_idx: int):
        for gid, start in list(self._active_start.items()):
            self.id_segments[gid].append((start, last_frame_idx))
        self._active_start.clear()


    def get_trajectory(self, gid: int) -> Optional[Dict]:
        """Return the complete record of the specified global_id, directly read the trajectory from the memory_by_id dictionary"""
        return self.memory_by_id.get(gid)

    def find_by_time_location(self,
                              time_s: float,
                              x: float,
                              y: float,
                              tol: float = 0.1) -> Optional[int]:
        """
        Given time & location, return the global_id closest to (x, y) in the same frame.
        Currently, a bounding box ±tol (normalized coordinates) is used to filter candidate objects, then the closest by Euclidean distance is selected.
        If no object falls within the box, return None.
        """
        frame = int(round(time_s * self.fps))
        objs = self.memory_by_time.get(frame, [])
        best_id = None
        best_d2 = float('inf')

        for obj in objs:
            dx = obj["x"] - x
            dy = obj["y"] - y

            # If w,h are present, use half-width and half-height gating (expand 1.5x for tolerance)
            if "w" in obj and "h" in obj and obj["w"] > 0 and obj["h"] > 0:
                half_w = obj["w"] * 0.75  # 1.5x bbox tolerance
                half_h = obj["h"] * 0.75
                if abs(dx) > half_w or abs(dy) > half_h:
                    continue
            else:
                # fallback: fixed tol window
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
        """Persist memory_by_id + id_segments as JSON"""
        out = {
            "fps": self.fps,
            "total_frames": self.total_frames,
            "memory_by_id": self.memory_by_id,
            "id_segments": self.id_segments,
            "memory_by_time": self.memory_by_time
        }
        Path(path).write_text(json.dumps(out, indent=2, ensure_ascii=False)) #Convert the Python object 'out' to JSON and write it to the path
        """
        Final format
        {
        "fps": 25.0,                  // Video frame rate
        "total_frames": 1000,         // (Assumed) total number of frames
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
                // ...subsequent records for each frame of the trajectory
            ]
            },
            "14": {
            "category": "truck",
            "trajectory": [
                { "frame": 0, "time": 0.0, "f_n": 0.0, "x": 0.12, "y": 0.33, "w":0.2, "h":0.1... },
                // ...
            ]
            }
            // ...other gids...
        },
        "id_segments": {
            "9": [
            [0, 10],
            [15, 25]
            ],
            "14": [
            [0, 5]
            ]
            // ...appearance intervals for each gid...
        }
        }
        """
    @classmethod
    def load_json(cls, path: str | Path) -> "MemoryBank":
        """Rebuild MemoryBank from JSON (read-only scenario)"""
        data = json.loads(Path(path).read_text())
        mb = cls(data["fps"], data.get("total_frames")) #cls(...) actually executes the constructor MemoryBank.__init__() (or the __init__() of a subclass), so mb is essentially an instance object of MemoryBank (or its subclass), not the class object itself.
        mb.memory_by_id = {int(k): v for k, v in data["memory_by_id"].items()}
        mb.id_segments  = {int(k): v for k, v in data["id_segments"].items()}
        # ---- Key fix: string keys ➜ integer keys ----
        raw = data["memory_by_time"]
        mb.memory_by_time = defaultdict(
            list,
            {int(k): v for k, v in raw.items()}
        )
        return mb