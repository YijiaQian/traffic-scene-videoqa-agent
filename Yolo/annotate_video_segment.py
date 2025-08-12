import os, cv2, uuid, datetime, tempfile
import numpy as np
import subprocess
from pathlib import Path
# ---------- Color pool (BGR) ----------
_COLOR_POOL = [(0,0,255), (255,0,0), (0,255,255), (0,255,0),
               (255,0,255), (255,255,0), (128,0,255)]


def avi_to_mp4_x264(i, o, fps):
    """Use FFmpeg to convert MJPG-AVI to standard H.264-AAC MP4"""
    cmd = [
        "/usr/local/bin/ffmpeg", "-y", "-loglevel", "error",
        "-r", str(fps), "-i", i,               # Specify frame rate to avoid VFR
        "-c:v", "libx264", "-preset", "slow",  # H.264
        "-crf", "23",
        "-pix_fmt", "yuv420p",                 # Compatible with all players
        "-movflags", "+faststart",             # Move moov atom to the front for streaming support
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
    Highlight multiple targets according to MemoryBank trajectories, save to the specified directory and return (dst_path, note_text)

    Parameters
    ----------
    src_path   : Original video path
    seg        : [start_time, end_time] (seconds)
    mb_segments: MemoryBank trajectory information
    fps_target : Output frame rate, default 1 fps
    out_dir    : Directory to save to; if None, use a temporary file
    prefix     : Prefix for generated file names
    """
    s, e = seg
    cap = cv2.VideoCapture(src_path)
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 25
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # ------------- 1. Calculate frame indices to read -------------
    frame_ids, t = [], s
    while t <= e + 1e-3:                  # Add a small tolerance
        frame_ids.append(int(round(t * fps_src)))
        t += 1.0 / fps_target

    color_map = {
        # Convert info['alias'] or gid to str and add prefix 'c'
        f"c{info['alias'] or info['gid']}": _COLOR_POOL[i % len(_COLOR_POOL)]
        for i, info in enumerate(mb_segments)
    }

    if out_dir is None:
        Path("/tmp").mkdir(exist_ok=True)
        ts_file = uuid.uuid4().hex[:6]
        raw_path = f"/tmp/{prefix}_{ts_file}.avi"   # MJPG temporary file
        dst_path = f"/tmp/{prefix}_{ts_file}.mp4"
    else:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        uid = uuid.uuid4().hex[:6]
        raw_path = os.path.join(out_dir, f"{prefix}_{ts}_{uid}.avi")
        dst_path = os.path.join(out_dir, f"{prefix}_{ts}_{uid}.mp4")

    # ---- MJPG-AVI Writer (platform independent) ----
    writer = cv2.VideoWriter(
        raw_path,
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps_target,
        (W, H),
        True
    )
    # ------------- 4. Write frames one by one -------------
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
  # ---------- 5. Transcode MJPG → H.264 MP4 ----------
    avi_to_mp4_x264(raw_path, dst_path, fps_target)
    os.remove(raw_path)                           # Clean up temporary file
    # ------------- 5. note text -------------
    note = "The targets have been highlighted in the video, and the ID in the tuple appearing in the questions below have been marked：\n"
    for key, color in color_map.items():
        note += f"- {key} is labeled with RGB{color[::-1]} points.\n"

    return dst_path, note