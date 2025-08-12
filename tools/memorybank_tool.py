# tools/memorybank_tool.py
from Yolo.utils_memory import get_mb
from Yolo.annotate_video_segment import annotate_video_segment
import os, sys, pathlib
def memorybank_tool(agent, tuples):
    """
    Use the YOLO memory bank to find video segment(s) covering the given object tuple(s).
    `tuples` is a list of strings like "(c14, 0.5, 0.09, 0.23)".
    Updates agent.context with a combined segment covering all listed objects and stores detailed trajectories.
    """
    video_path = agent.video_path
    duration = agent.duration
    mb = agent.memory_bank  # pre-loaded MemoryBank object for the video
    mb_segments = []
    for tup in tuples:
        # Parse the tuple string into components (format: (cID, f_n, x, y))
        parts = tup.strip("()").split(",")
        if len(parts) != 4:
            continue
        c_str, f_n_str, x_str, y_str = [p.strip() for p in parts]
        try:
            f_n = float(f_n_str); x = float(x_str); y = float(y_str)
        except ValueError:
            continue
        alias_c = None
        if c_str.lower().startswith('c'):
            try:
                alias_c = int(c_str[1:])
            except ValueError:
                alias_c = None
        t_sec = f_n * duration  # actual time in seconds for the normalized frame index
        gid = mb.find_by_time_location(t_sec, x, y)
        if gid is None:
            continue
        # Record mapping from question's alias ID to actual global track id
        if alias_c is not None:
            mb.alias_of[alias_c] = gid
        traj = mb.get_trajectory(gid)
        if not traj:
            continue
        seg = [traj['trajectory'][0]['time'], traj['trajectory'][-1]['time']]
        mb_segments.append({
            "gid": gid,
            "alias": str(alias_c) if alias_c is not None else None,
            "segment": seg,
            "category": traj['category'],
            "trajectory": traj['trajectory']
        })
    # Store memory bank results in agent context
    agent.context['mb_segments'] = mb_segments
    if not mb_segments:
        agent.context['segment']         = [0, duration]
        agent.context['used_video_path'] = video_path
        return "MemoryBank: No object found"

    # -------- 1) Calculate the union segment ----------
    seg_start = min(s['segment'][0] for s in mb_segments)
    seg_end   = max(s['segment'][1] for s in mb_segments)
    MIN_LEN   = getattr(agent, "MIN_SEG_LEN", 16)
    if seg_end - seg_start < MIN_LEN:
        pad = (MIN_LEN - (seg_end - seg_start)) / 2
        seg_start = max(0, seg_start - pad)
        seg_end   = min(duration, seg_end + pad)
    combined_seg = [seg_start, seg_end]
    agent.context['segment'] = combined_seg

    # -------- 2) Call annotate_video_segment ----------
    # Will automatically crop [s,e] and draw boxes on all mb_segments
    annotated_path, note_text = annotate_video_segment(
        video_path,
        combined_seg,
        mb_segments,
        fps_target=2.0,          # your original default value
        out_dir="/workspace/VideoMind/outputs_2b/tum_traffic_annotatedvideos" # can be changed
    )
    agent.context['used_video_path'] = annotated_path
    agent.context['note_text']      = note_text  
    # -------- 3) Recalculate f_n' in the tuple ----------
    span_len = combined_seg[1] - combined_seg[0]
    tuple_map = {}
    for item in mb_segments:
        alias_or_gid = item['alias'] if item['alias'] is not None else item['gid']
        first = item['trajectory'][0]          # first appearance
        t_abs = first['time']
        f_new = round((t_abs - seg_start) / span_len, 3)
        x_new = round(first['x'], 3)
        y_new = round(first['y'], 3)
        old = f"(c{alias_or_gid}, {first['f_n']:.2f}, {first['x']:.2f}, {first['y']:.2f})"
        new = f"(c{alias_or_gid}, {f_new:.2f}, {x_new:.2f}, {y_new:.2f})"
        tuple_map[old] = new
    agent.context['tuple_map'] = tuple_map

    return f"MemoryBank: segment {combined_seg} saved to {os.path.basename(annotated_path)}"
