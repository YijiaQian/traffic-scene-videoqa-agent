import cv2, json, os
from ultralytics import YOLO
from collections import defaultdict

# ---------- 配置 ----------
SRC_VIDEO = "video.mp4"
DST_VIDEO = "video_annot.mp4"
INDEX_JSON = "id_index.json"
MODEL_WEIGHTS = "yolo11m.pt"
#TRACKER_CFG = "bytetrack.yaml"   # 推荐，见下文
TRACKER_CFG = "/workspace/VideoMind/Yolo/botsort.yml" 
FPS_OVERRIDE = None              # 若需将标注视频输出为固定帧率，可在此指定
# --------------------------

model = YOLO(MODEL_WEIGHTS)
results = model.track(
    SRC_VIDEO,
    tracker=TRACKER_CFG,  # 开启 ByteTrack / DeepSORT，减少 ID-switch
    persist=True,         # 保存 boxes.id / boxes.cls 等结果
    stream=True           # 按帧迭代结果
)

# 打开输入视频取得帧率与尺寸，用于写输出
cap = cv2.VideoCapture(SRC_VIDEO)
src_fps = cap.get(cv2.CAP_PROP_FPS)
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap.release()

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out_fps = FPS_OVERRIDE or src_fps
writer = cv2.VideoWriter(DST_VIDEO, fourcc, out_fps, (width, height))

# MemoryBank 级别的索引：{id: {"category":str, "segments":[(start,end),...]}}
id_index = defaultdict(lambda: {"category": None, "segments": []})
active_segment_start = {}  # id -> segment_start_frame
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

            # 1) 绘制框与 ID
            cv2.rectangle(im, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(im, f"{cat}-{tid}", (x1, y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

            # 2) 更新索引
            if id_index[tid]["category"] is None:
                id_index[tid]["category"] = cat
            # 若 id 首次出现或上帧不存在，记录 segment 起始
            if tid not in active_segment_start:
                active_segment_start[tid] = frame_idx

        # 检测哪些 id 在这一帧消失（说明 segment 结束）
        current_ids = set(map(int, result.boxes.id.cpu().tolist()))
        for tid in list(active_segment_start.keys()):
            if tid not in current_ids:
                seg_start = active_segment_start.pop(tid)
                id_index[tid]["segments"].append((seg_start, frame_idx-1))

    writer.write(im)
    frame_idx += 1

# 余下仍 active 的 id：补全尾段
for tid, seg_start in active_segment_start.items():
    id_index[tid]["segments"].append((seg_start, frame_idx-1))

writer.release()

# 保存 JSON 索引（帧号形式，方便 grounder 精确裁剪）
with open(INDEX_JSON, "w") as f:
    json.dump(id_index, f, indent=2)
