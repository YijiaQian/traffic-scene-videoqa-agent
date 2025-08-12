# tools/verifier_tool.py
import torch
from videomind.constants import GROUNDER_PROMPT, PLANNER_PROMPT, VERIFIER_PROMPT
from videomind.dataset.utils import process_vision_info
def verifier_tool(agent):
    """
    If multiple candidate segments exist in agent.context['candidates'], uses the Verifier model to pick the best segment.
    Updates agent.context['segment'] to the chosen segment.
    """
    model = agent.verifier_model
    processor = agent.processor
    question = agent.current_question  # store the original question in agent before calling verifier
    duration = agent.duration
    candidates = agent.context.get('candidates', [])
    if not candidates or len(candidates) <= 1:
        return "Verifier: Only one or no candidate segment; no verification needed."
    scores = []
    top_candidates = candidates[:5]  # consider at most top-5 segments
    for seg in top_candidates:
        s0, e0 = seg
        # Ensure a minimum length for the segment (at least 2 seconds)
        if e0 - s0 < 2.0:
            e0 = min(duration, s0 + 2.0)
        # Expand segment outward by 50% on each side for context
        offset = (e0 - s0) / 2
        s1 = max(0, s0 - offset); e1 = min(duration, e0 + offset)
        # Prepare input with the expanded video segment and the question
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": agent.video_path,
                     "num_threads": agent.num_threads,
                     "video_start": s1, "video_end": e1,
                     "min_pixels": 36 * 28 * 28, "max_pixels": 64 * 28 * 28,
                     "max_frames": 16, "fps": 2.0
                    },
                    {"type": "text", "text": VERIFIER_PROMPT.format(question)}
                ]
            }
        ]
        text_input = processor.apply_chat_template(messages, add_generation_prompt=True)
        images, videos = process_vision_info(messages)
        data = processor(text=[text_input], images=images, videos=videos, return_tensors='pt').to(agent.device)
        # Insert special segment tokens (if using Qwen-VL, which supports <seg_s> and <seg_e>)
        if hasattr(model.config, 'seg_s_token_id'):
            # Calculate frame positions for start and end within the expanded clip
            num_frames = int(data.video_grid_thw[0][0])  # total frames processed
            pos_s = int(round(((s0 - s1) / (e1 - s1)) * num_frames))
            pos_e = int(round(((e0 - s1) / (e1 - s1)) * num_frames))
            base_idx = (data.input_ids[0] == model.config.vision_start_token_id).nonzero(as_tuple=True)[0].item()
            # Insert segment start/end tokens at calculated positions in input_ids
            seg_s_id = model.config.seg_s_token_id; seg_e_id = model.config.seg_e_token_id
            input_ids = data.input_ids[0].tolist()
            input_ids.insert(base_idx + 1 + pos_s, seg_s_id)
            input_ids.insert(base_idx + 2 + pos_e, seg_e_id)
            data.input_ids = torch.tensor([input_ids]).to(agent.device)
            data.attention_mask = torch.ones_like(data.input_ids)
        # Run verifier model (assuming it outputs logits for "Yes"/"No" as last token probabilities)
        model.set_adapter('verifier')
        with torch.no_grad():
            logits = model(**data).logits  # shape: (1, seq_len, vocab_size)
        # Compute a score indicating how likely this segment answers the question
        # (Assume vocabulary indices for "Yes" and "No" if known, e.g., 9454 for 'Yes', 2753 for 'No')
        yes_score = float(logits[0, -1, 9454]) if logits is not None else -1e9
        no_score  = float(logits[0, -1, 2753]) if logits is not None else -1e9
        scores.append(yes_score - no_score)
    # Select the segment with the highest score
    best_index = max(range(len(scores)), key=lambda i: scores[i])
    best_segment = top_candidates[best_index]
    agent.context['segment'] = best_segment
    return f"Verifier: Selected segment {best_segment} as best answer context"
