# tools/localizer_tool.py
from tools.memorybank_tool import memorybank_tool
from tools.localizer import locate_first_last

def localizer_tool(agent, tuple):
    """
    For a question asking about first and last frame locations of an object,
    returns the object's coordinates in its first and last appearance frames.
    `tuple` is a string like "(c5, 0.32, 0.41, 0.07)" referencing the object.
    """
    # Use MemoryBank to ensure we have the object's trajectory
    memorybank_tool(agent, [tuple])
    mb_segments = agent.context.get('mb_segments', [])
    if not mb_segments:
        return "Localizer: Object not found in video."
    # Assuming memorybank_tool stored one trajectory for the given object tuple
    traj = mb_segments[0]['trajectory']
    if not traj:
        return "Localizer: No trajectory data."
    first_frame = traj[0]
    last_frame  = traj[-1]
    c_id = mb_segments[0]['alias'] or mb_segments[0]['gid']
    result = [
        (f"c{c_id}", round(first_frame['frame_norm'], 2), round(first_frame['x'], 2), round(first_frame['y'], 2)),
        (f"c{c_id}", round(last_frame['frame_norm'], 2),  round(last_frame['x'], 2),  round(last_frame['y'], 2))
    ]
    # Format as string output matching expected answer format
    answer = f"[({result[0][0]}, {result[0][1]}, {result[0][2]}, {result[0][3]}), " \
             f"({result[1][0]}, {result[1][1]}, {result[1][2]}, {result[1][3]})]"
    agent.context['answer'] = answer
    return answer