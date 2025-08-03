import os, cv2, uuid, datetime, tempfile
import numpy as np
import subprocess
from pathlib import Path
# ---------- 颜色池（BGR）----------
_COLOR_POOL = [(0,0,255), (255,0,0), (0,255,255), (0,255,0),
               (255,0,255), (255,255,0), (128,0,255)]


def avi_to_mp4_x264(i, o, fps):
    """用 FFmpeg 把 MJPG-AVI 转成通用 H.264-AAC MP4"""
    cmd = [
        "/usr/local/bin/ffmpeg", "-y", "-loglevel", "error",
        "-r", str(fps), "-i", i,               # 明确帧率，防止 VFR
        "-c:v", "libx264", "-preset", "slow",  # H.264
        "-crf", "23",
        "-pix_fmt", "yuv420p",                 # 兼容所有播放器
        "-movflags", "+faststart",             # moov atom 前移，支持流式
        "-c:a", "aac", "-b:a", "128k",
        o
    ]
    subprocess.check_call(cmd)
    
def annotate_video_segment(src_path : str,
                           seg      : list[float|int, float|int],
                           mb_segments : list[dict],
                           fps_target  : float = 1.0,
                           out_dir     : str|None = None,
                           prefix      : str = "highlight") -> tuple[str,str]:
    """
    根据 MemoryBank 轨迹高亮多个目标，保存到指定目录并返回 (dst_path, note_text)

    Parameters
    ----------
    src_path   : 原始视频路径
    seg        : [start_time, end_time] (秒)
    mb_segments: MemoryBank 轨迹信息
    fps_target : 输出帧率，默认 1 fps
    out_dir    : 想保存到的目录；None 时用临时文件
    prefix     : 生成文件名前缀
    """
    s, e = seg
    cap = cv2.VideoCapture(src_path)
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 25
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # ------------- 1. 计算要读取的帧下标 -------------
    frame_ids, t = [], s
    while t <= e + 1e-3:                  # 加一点容差
        frame_ids.append(int(round(t * fps_src)))
        t += 1.0 / fps_target

    # ------------- 2. alias / gid → 颜色 -------------
    # color_map = {
    #     (info['alias'] or str(info['gid'])): _COLOR_POOL[i % len(_COLOR_POOL)]
    #     for i, info in enumerate(mb_segments)
    # }
    color_map = {
        # 把 info['alias'] 或 gid 转成 str 后加前缀 'c'
        f"c{info['alias'] or info['gid']}": _COLOR_POOL[i % len(_COLOR_POOL)]
        for i, info in enumerate(mb_segments)
    }
    # ------------- 3. 输出文件名 -------------
    # if out_dir is None:
    #     import tempfile
    #     fd, dst_path = tempfile.mkstemp(suffix=".mp4")
    #     os.close(fd)
    # else:
    #     Path(out_dir).mkdir(parents=True, exist_ok=True)
    #     ts  = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    #     uid = uuid.uuid4().hex[:6]
    #     dst_path = os.path.join(out_dir, f"{prefix}_{ts}_{uid}.mp4")

    # writer = cv2.VideoWriter(
    #     dst_path,
    #     cv2.VideoWriter_fourcc(*'mp4v'),
    #     fps_target,
    #     (W, H)
    # )
    if out_dir is None:
        Path("/tmp").mkdir(exist_ok=True)
        ts_file = uuid.uuid4().hex[:6]
        raw_path = f"/tmp/{prefix}_{ts_file}.avi"   # MJPG 临时文件
        dst_path = f"/tmp/{prefix}_{ts_file}.mp4"
    else:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        uid = uuid.uuid4().hex[:6]
        raw_path = os.path.join(out_dir, f"{prefix}_{ts}_{uid}.avi")
        dst_path = os.path.join(out_dir, f"{prefix}_{ts}_{uid}.mp4")

    # ---- MJPG-AVI Writer (完全不挑平台) ----
    writer = cv2.VideoWriter(
        raw_path,
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps_target,
        (W, H),
        True
    )
    # ------------- 4. 逐帧写入 -------------
    for fid in frame_ids:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
        ok, frame = cap.read()
        if not ok:
            break
        t_curr = fid / fps_src
        for key, color in color_map.items():
            # traj = next(s for s in mb_segments if (s['alias'] or str(s['gid'])) == key)['trajectory']
            traj = next(
                s for s in mb_segments
                if f"c{s['alias'] or s['gid']}" == key
            )['trajectory']            
            nearest = min(traj, key=lambda p: abs(p['time'] - t_curr))
            if abs(nearest['time'] - t_curr) <= 0.5:
                cx, cy = int(nearest['x']*W), int(nearest['y']*H)
                cv2.circle(frame, (cx, cy), 5, color, -1)
                cv2.putText(frame, key, (cx+8, cy-8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        writer.write(frame)

    cap.release(); writer.release()
  # ---------- 5. 转码 MJPG → H.264 MP4 ----------
    avi_to_mp4_x264(raw_path, dst_path, fps_target)
    os.remove(raw_path)                           # 清理临时文件
    # ------------- 5. note 文本 -------------
    note = "The targets have been highlighted in the video, and the ID in the tuple appearing in the questions below have been marked：\n"
    for key, color in color_map.items():
        note += f"- {key} is labeled with RGB{color[::-1]} points.\n"

    return dst_path, note