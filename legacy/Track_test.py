from ultralytics import YOLO
from pathlib import Path
import subprocess
def avi_to_mp4_x264(i, o):
    cmd = [
        "/usr/local/bin/ffmpeg", "-y", "-i", i,
        "-c:v", "libx264", "-preset", "slow", "-crf", "23",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-c:a", "aac", "-b:a", "128k",
        o
    ]
    subprocess.run(cmd, check=True)

model = YOLO("yolo11m.pt")  # Load an official Detect model
#results = model.track("/workspace/data/raw_videos/compressed_accident_data_log_ws_01_2022-04-07-13-44-43_272__s40_n_cam_near_image_raw_video_part11.mp4", save=True, tracker="bytetrack.yaml")  # Tracking with default tracker
avi_to_mp4_x264("/workspace/VideoMind/runs/detect/track4/compressed_accident_data_log_ws_01_2022-04-07-13-44-43_272__s40_n_cam_near_image_raw_video_part11.avi", "/workspace/VideoMind/runs/detect/track4/compressed_accident_data_log_ws_01_2022-04-07-13-44-43_272__s40_n_cam_near_image_raw_video_part11.mp4")