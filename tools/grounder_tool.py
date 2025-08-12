# tools/grounder_tool.py
from videomind.utils.parser import parse_query
from videomind.constants import GROUNDER_PROMPT, PLANNER_PROMPT, VERIFIER_PROMPT
from videomind.dataset.utils import process_vision_info

TUPLE_GUIDE = (
    "Format note: In TUMTraffic-VideoQA, an object's position in a frame is "
    "denoted by a 4-tuple **(c, f_n, x, y)** where\n"
    "- c  : unique track id\n"
    "- f_n: normalised frame index\n"
    "- x,y: normalised bbox-centre coordinates\n"
)
def grounder_tool(agent, question):
    """
    Uses the visual-language Grounder model to propose relevant time segment(s) for the question.
    Updates agent.context with candidate segments and sets the top segment in agent.context['segment'].
    """
    model = agent.grounder_model        # Model with grounder adapter loaded
    processor = agent.processor         # Processor for preparing model inputs
    duration = agent.duration
    # Preprocess question (some datasets require normalization, parse_query handles that)
    query_text = parse_query(question)
    # Construct multimodal input with the video and question for the Grounder
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant.\n" + TUPLE_GUIDE   # ★ 插入
        },
        {
            "role": "user",
            "content": [
                {"type": "video", "video": agent.video_path,
                 "num_threads": agent.num_threads,
                 "min_pixels": 36 * 28 * 28, "max_pixels": 64 * 28 * 28,
                 "max_frames": 30, "fps": 1.0
                },
                {"type": "text", "text": GROUNDER_PROMPT.format(query_text)}
            ]
        }
    ]
    # Prepare model input tensor
    text_input = processor.apply_chat_template(messages, add_generation_prompt=True)
    images, videos = process_vision_info(messages)  # encodes video frames and text
    data = processor(text=[text_input], images=images, videos=videos, return_tensors='pt').to(agent.device)
    # Run the grounder model to get segment predictions
    model.set_adapter('grounder')
    output_ids = model.generate(**data, do_sample=False, temperature=None, top_p=None, top_k=None, max_new_tokens=256)
    response = processor.decode(output_ids[0, data.input_ids.shape[1]:], skip_special_tokens=True)
    # Parse model outputs for segments (assuming model.reg stores prediction tensor as in Qwen-VL)
    if hasattr(model, 'reg') and len(model.reg) > 0:
        blob = model.reg[0].cpu().float()  # shape: (N, 3) for [start_norm, end_norm, confidence]
        pred_segments = (blob[:, :2] * duration).clamp(min=0, max=duration).tolist()
        conf_scores   = blob[:, -1].tolist()
        # Sort segments by confidence descending
        sorted_indices = sorted(range(len(conf_scores)), key=lambda i: conf_scores[i], reverse=True)
        pred_segments = [pred_segments[i] for i in sorted_indices]
        conf_scores   = [conf_scores[i] for i in sorted_indices]
    else:
        # Fallback: no prediction, use full video duration
        pred_segments = [[0, duration]]
        conf_scores   = [0.0]
    # Store candidates and choose the top one
    agent.context['candidates'] = pred_segments
    agent.context['segment'] = pred_segments[0]
    return f"Grounder: Proposed segment {pred_segments[0]} (score {conf_scores[0]:.2f})"
