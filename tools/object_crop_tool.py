# tools/object_crop_tool.py
import os
from Yolo.extract_crops import extract_object_crops

def object_crop_tool(agent, object_ids):
    """
    Extracts image crops for the specified object IDs (aliases) from the video.
    `object_ids` is a list of strings like ["c5", "c23"] corresponding to object aliases in the question.
    Stores file paths of cropped images in agent.context['crops'] for use by the Answerer.
    """
    mb_segments = agent.context.get('mb_segments', [])
    if not mb_segments:
        return "ObjectCrop: No tracked objects available for cropping."
    # Find trajectories for the requested object alias IDs
    targets = []
    for obj_id in object_ids:
        if obj_id.lower().startswith('c'):
            try:
                alias_id = int(obj_id[1:])
            except ValueError:
                continue
            for seg in mb_segments:
                if seg['alias'] and int(seg['alias']) == alias_id:
                    targets.append(seg)
    if not targets:
        return f"ObjectCrop: No matching objects for IDs {object_ids}."
    # Prepare output directory for crops
    video_name = os.path.splitext(os.path.basename(agent.video_path))[0]
    crop_dir = os.path.join(agent.crops_output_dir, video_name)
    os.makedirs(crop_dir, exist_ok=True)
    # Extract crops for each target object (choose best representative frame internally)
    crops_info = extract_object_crops(
        video_path=agent.video_path,
        mb_segments=targets,
        out_dir=crop_dir,
        prefix="crop",
        tuple_targets= None  # None -> extract_object_crops will pick the frame
    )
    crop_paths = [ci["path"] for ci in crops_info]
    agent.context['crops'] = crop_paths
    return f"ObjectCrop: Extracted {len(crop_paths)} crop(s) for objects {object_ids}"
