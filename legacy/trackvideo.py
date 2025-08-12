import cv2, json, os
from ultralytics import YOLO
from collections import defaultdict

SRC_VIDEO = "video.mp4"
DST_VIDEO = "video_annot.mp4"
INDEX_JSON = "id_index.json"
MODEL_WEIGHTS = "yolo11m.pt"
#TRACKER_CFG = "bytetrack.yaml"
TRACKER_CFG = "/workspace/VideoMind/Yolo/botsort.yml" 
FPS_OVERRIDE = None    
# --------------------------

model = YOLO(MODEL_WEIGHTS)
results = model.track(
    SRC_VIDEO,
    tracker=TRACKER_CFG,  
    persist=True,         
    stream=True           
)

cap = cv2.VideoCapture(SRC_VIDEO)
src_fps = cap.get(cv2.CAP_PROP_FPS)
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap.release()

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out_fps = FPS_OVERRIDE or src_fps
writer = cv2.VideoWriter(DST_VIDEO, fourcc, out_fps, (width, height))

id_index = defaultdict(lambda: {"category": None, "segments": []})
active_segment_start = {} 
frame_idx = 0

for result in results:
    im = result.orig_img.copy()

    # 遍历检测框
    if result.boxes.id is not None:
        for xyxy, cls, tid in zip(result.boxes.xyxy.cpu(),
                                  result.boxes.cls.cpu().tolist(),
                                  result.boxes.id.cpu().tolist()):
            x1, y1, x2, y2 = map(int, xyxy)
            cat = model.names[int(cls)]
            tid  = int(tid)

            cv2.rectangle(im, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(im, f"{cat}-{tid}", (x1, y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

            if id_index[tid]["category"] is None:
                id_index[tid]["category"] = cat
            if tid not in active_segment_start:
                active_segment_start[tid] = frame_idx
        current_ids = set(map(int, result.boxes.id.cpu().tolist()))
        for tid in list(active_segment_start.keys()):
            if tid not in current_ids:
                seg_start = active_segment_start.pop(tid)
                id_index[tid]["segments"].append((seg_start, frame_idx-1))

    writer.write(im)
    frame_idx += 1

for tid, seg_start in active_segment_start.items():
    id_index[tid]["segments"].append((seg_start, frame_idx-1))

writer.release()

with open(INDEX_JSON, "w") as f:
    json.dump(id_index, f, indent=2)
