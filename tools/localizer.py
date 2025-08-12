# videomind/tools/localizer.py
from Yolo.utils_memory import get_mb

def locate_first_last(video_path: str,
                      tuple_info: tuple,
                      duration: float,
                      json_folder: str):
    """
    Given (c?, f_n, x, y) from the question, return
    [(c, 0, x0, y0), (c, 1, x1, y1)] ; return None if failed
    """
    alias_c, f_n, x_mid, y_mid = tuple_info
    mb = get_mb(video_path, json_folder)
    gid = mb.find_by_time_location(f_n * duration, x_mid, y_mid)
    if gid is None:
        return None

    traj = mb.get_trajectory(gid).get('trajectory', [])
    if not traj:
        return None

    first, last = traj[0], traj[-1]
    
    cid = f"c{alias_c or gid}"
    return [
        (cid, first['f_n'], round(first['x'], 2), round(first['y'], 2)),
        (cid, last['f_n'], round(last['x'], 2), round(last['y'], 2))
    ]
