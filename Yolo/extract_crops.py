# Yolo/extract_crops.py
import os
import os.path as osp
import cv2
from typing import List, Dict, Any, Optional, Tuple

DEFAULT_SIDE_PCT = 0.10  # 当轨迹无尺寸信息时，裁10%短边

def _ensure_dir(d: str) -> str:
    if not osp.exists(d):
        os.makedirs(d, exist_ok=True)
    return d

def _norm_to_abs(v: float, scale: int) -> int:
    """归一化坐标转像素；若 v>1 则视为像素直接返回。"""
    return int(v * scale) if v <= 1.0 else int(v)

def _get_box_from_traj_item(item: Dict[str, Any], W: int, H: int,
                            fallback_side_pct: float = DEFAULT_SIDE_PCT
                            ) -> Tuple[int, int, int, int]:
    """
    从轨迹点抽取像素级 bbox (x1,y1,x2,y2)。
    支持以下字段：
      - 'bbox': [x1,y1,x2,y2] (norm或像素)
      - 'w','h' + 中心 'x','y'
      - 仅 'x','y'（fallback: 固定百分比窗口）
    """
    # 1) bbox 直接用
    if 'bbox' in item and item['bbox'] is not None:
        x1, y1, x2, y2 = item['bbox']
        x1 = _norm_to_abs(x1, W); x2 = _norm_to_abs(x2, W)
        y1 = _norm_to_abs(y1, H); y2 = _norm_to_abs(y2, H)
        print("use x1,y1,x2,y2 to crop")
        return x1, y1, x2, y2

    # 2) 中心 + 宽高
    if all(k in item for k in ('x','y','w','h')):
        cx = item['x']; cy = item['y']; w = item['w']; h = item['h']
        if cx <= 1 and cy <= 1 and w <= 1 and h <= 1:
            cx *= W; cy *= H; w *= W; h *= H
        x1 = int(cx - w/2); x2 = int(cx + w/2)
        y1 = int(cy - h/2); y2 = int(cy + h/2)
        print("use 'x','y','w','h' to crop")
        return x1, y1, x2, y2

    # 3) 仅中心点 -> 用 fallback 百分比
    if 'x' in item and 'y' in item:
        cx = _norm_to_abs(item['x'], W)
        cy = _norm_to_abs(item['y'], H)
        side = int(min(W,H) * fallback_side_pct)
        x1 = cx - side//2; x2 = cx + side//2
        y1 = cy - side//2; y2 = cy + side//2
        print("use only center to crop")
        return x1, y1, x2, y2

    raise KeyError("Trajectory item缺少足够的位置信息，无法裁剪。")

def _grab_frame(video_path: str, t_sec: Optional[float] = None,
                frame_idx: Optional[int] = None):
    cap = cv2.VideoCapture(video_path)
    if t_sec is not None:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(t_sec, 0.0)*1000.0) #change to milisecond 
    elif frame_idx is not None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None

def _select_repr_item(traj_list: List[Dict[str, Any]]):
    """优先选 bbox 面积最大；退到 w*h；再退无尺寸→列表中点。"""
    if not traj_list:
        return None

    best = None
    best_area = -1.0
    n = len(traj_list)
    for it in traj_list:
        # bbox area
        if 'bbox' in it and it['bbox'] is not None:
            x1,y1,x2,y2 = it['bbox']
            area = (x2-x1)*(y2-y1) if max(it['bbox'])>1 else (x2-x1)*(y2-y1)  # 相对值即可
        elif 'w' in it and 'h' in it:
            area = it['w']*it['h']
        else:
            area = 0.0
        if area > best_area:
            best_area = area
            best = it
    if best is not None and best_area > 0:
        return best
    # fallback: 中间帧
    return traj_list[n//2]

def extract_object_crops(
    video_path: str,
    mb_segments: List[Dict[str, Any]],
    out_dir: str,
    prefix: str = "crop",
    pad_ratio: float = 0.15,
    max_side: int = 384,
    force_square: bool = False,
    tuple_targets: Optional[Dict[int, List[Tuple[float,float,float]]]] = None,
):
    """
    从视频中裁剪 MemoryBank 轨迹对应对象的代表性静态图。

    Parameters
    ----------
    mb_segments : list[dict]
        每项至少包含 {'gid','alias','category','trajectory':list}
        trajectory 内轨迹点可含 'bbox'(norm), 或 'x','y','w','h'。
    pad_ratio : float
        在 bbox 基础上膨胀比例（相对宽/高）。
    """
    _ensure_dir(out_dir)

    cap = cv2.VideoCapture(video_path)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frame_cnt = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    duration = frame_cnt / fps if fps > 0 else 0
    cap.release()

    results = []
    print("[extract] begin", out_dir, len(mb_segments))
    for idx, seg in enumerate(mb_segments):
        traj_list = seg['trajectory']
        alias_raw = seg.get('alias')
        alias = int(alias_raw) if alias_raw is not None else None   # ★ 加这一行替换原 alias
        gid   = seg['gid']

        # ---------- 需裁剪的 item 列表 ----------
        items_to_crop = []

        # (1) 面积最大帧
        rep_item = _select_repr_item(traj_list)
        if rep_item:
            items_to_crop.append( ("max", rep_item) ) #add tuple

        # (2) 题面 tuple 指向帧
        if tuple_targets and alias in tuple_targets:
            for j, (f_n, _, _) in enumerate(tuple_targets[alias]):
                # 目标时间
                t_target = f_n * duration
                # 轨迹里找 time 最近的项
                best = min(traj_list, key=lambda it: abs(it.get("time", t_target) - t_target))
                items_to_crop.append( (f"tuple-{j}", best) )
                # 如果只想要一个 tuple 帧，把上行改成 `break`

        # ---------- 抽帧裁剪 ----------
        for tag, item in items_to_crop:
            t = item.get('time')
            fr = item.get('frame')
            frame = _grab_frame(video_path, t_sec=t, frame_idx=fr)
            if frame is None:
                continue

            x1,y1,x2,y2 = _get_box_from_traj_item(item, W, H)

            # pad
            w = x2 - x1; h = y2 - y1
            padw = int(w * pad_ratio); padh = int(h * pad_ratio)
            x1 = max(0, x1-padw); y1 = max(0, y1-padh)
            x2 = min(W, x2+padw); y2 = min(H, y2+padh)

            if force_square:
                side = max(x2-x1, y2-y1)
                cx = (x1+x2)//2; cy = (y1+y2)//2
                x1 = max(0, cx-side//2); y1 = max(0, cy-side//2)
                x2 = min(W, x1+side);   y2 = min(H, y1+side)

            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            # resize ↓
            h0,w0 = crop.shape[:2]
            scale = min(max_side/max(h0,w0), 1.0)
            if scale != 1.0:
                crop = cv2.resize(crop,(int(w0*scale),int(h0*scale)),interpolation=cv2.INTER_AREA)

            out_path = osp.join(out_dir, f"{prefix}_gid{gid}_{tag}.png")
            cv2.imwrite(out_path, crop)

            results.append({
                "alias": alias,
                "gid": gid,
                "category": seg.get('category'),
                "path": out_path,
                "src": tag,          # 'max' or 'tuple‑i'
                "time": t,
                "bbox": [x1, y1, x2, y2],
            })

    return results
