# tools/answerer_tool.py
from videomind.dataset.utils import process_vision_info
from langchain_core.messages import SystemMessage, HumanMessage

TUPLE_GUIDE = (
    "Format note: In TUMTraffic-VideoQA, an object's position in a frame is "
    "denoted by a 4-tuple **(c, f_n, x, y)** where\n"
    "- c  : unique track id\n"
    "- f_n: normalised frame index\n"
    "- x,y: normalised bbox-centre coordinates\n"
)

def answerer_tool(agent, question):
    """
    Uses the Answerer model to generate the final answer, given the current context (selected video segment and any object crop images).
    It utilizes agent.context['segment'] for video timeframe and agent.context['crops'] for images (if any).
    """
    agent.model.disable_adapter_layers()
    question = agent.current_question
    for old, new in agent.context.get("tuple_map", {}).items():
        question = question.replace(old, new)

    used_video = agent.context.get("used_video_path", agent.video_path)

    model = agent.answerer_model
    processor = agent.processor
    duration = agent.duration
    # Determine video segment to focus on (from context, default to full video if not set)
    segment = agent.context.get('segment', [0, duration])
    s, e = segment
    # If MemoryBank was used, optionally highlight tracked objects in the video segment for better visual input
    if used_video != agent.video_path:
        # Already cropped, the relative start point becomes 0
        s, e = 0, e - s
    fps = 2.0                       # If you want to change the frame rate later, just change this line
    duration_sec = e - s            # Segment duration in seconds
    nframes_guess = round(duration_sec * fps)
    nframes_final = max(2, min(31, nframes_guess))   # Ensure it falls within [2, 31]
    # Construct system message based on available crops (close-up images)
    system_msg = "You are a helpful video QA assistant." + TUPLE_GUIDE
    if agent.context.get('crops'):
        system_msg += (
            "\nWhen close-up object images are provided and the question is about object details, classification, or comparison, "
            "focus primarily on those images to answer. The image crops is the clearest view of the object correspond to the object(s) referenced in the question."
        )
    # If question appears to be asking for an object description, provide format guidance
    desc_keywords = ("main features of", "key details of", "main visual characteristics of",
                     "main characteristics of", "distinguishing features of",
                     "describe its appearance", "visual description of")
    q_lower = question.lower()
    if any(kw in q_lower for kw in desc_keywords) and "(" in question:
        system_msg += "\nFormat your answer by starting with the object's tuple followed by a description of its key visual features."
    # Build the multimodal input message for the Answerer
    
    user_prompt = agent.context.get('note_text', '') + question
    user_content = [
        {"type": "video", "video": used_video,
         "video_start": s, "video_end": e,
         "num_threads": agent.num_threads,
         "fps": 2.0,
         "min_pixels": 64 * 28 * 28, "max_pixels": 128 * 28 * 28,
         "max_frames": 32
        },
        {"type": "text", "text": user_prompt}
    ]
    # Include up to 4 object crop images if present
    for img_path in agent.context.get('crops', [])[:4]:
        user_content.append({"type": "image", "image": img_path})
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_content}
    ]
    # Prepare model input and generate answer
    text_input = processor.apply_chat_template(messages, add_generation_prompt=True)
    images, videos = process_vision_info(messages)
    data = processor(text=[text_input], images=images, videos=videos, return_tensors='pt').to(agent.device)
    output_ids = model.generate(**data, do_sample=False, temperature=None, top_p=None, top_k=None, max_new_tokens=256)
    raw_answer = processor.decode(output_ids[0, data.input_ids.shape[1]:], skip_special_tokens=True).strip()
    # Post-process answer for yes/no or multiple-choice formatting if needed
    # If question expects a yes/no (question starts with a verb like "Is", "Does", etc)
    # first_word = question.strip().split()[0].lower()
    # yes_no_verbs = {"is","are","am","was","were","do","does","did","can","could","will","would","shall","should","may","might","must"}
    # if first_word in yes_no_verbs:
    #     # Output only "Yes" or "No"
    #     raw_answer = "Yes" if raw_answer.lower().startswith("yes") else ("No" if raw_answer.lower().startswith("no") else raw_answer)
    # # If question provided multiple-choice options, return just the option letter if found
    # if "Options:" in question:
    #     import re
    #     match = re.search(r'\b([A-D])\b', raw_answer)
    #     if match:
    #         raw_answer = match.group(1)
    # agent.context['answer'] = raw_answer
    # ---------- F. Secondary formatting ----------
    final_answer = postprocess_with_gpt(agent, question, raw_answer)

    agent.context['answer'] = final_answer
    return final_answer

def postprocess_with_gpt(agent, question: str, raw: str) -> str:
    """
    Let GPT-4o-mini reformat the output of the Answerer according to the rules.
    """
    sys = SystemMessage(content=
        "You are a strict answer formatter.\n"
        "• If the question asks for the **first & last frame location** of an object "
        "(typically contains words like 'first frame' AND 'last frame'), "
        "return **exactly** the list of two tuples in the form "
        "[(cID, f_first, x_first, y_first), (cID, f_last, x_last, y_last)]. "
        "No extra text.\n"
        "• If the question is multiple-choice (contains the string 'Options:'), "
        "return only the option letter (A/B/C/D). If the Model answer doesn't give the letter, you need to pick one letter from the question options comparing the meaning of the model answer with the options\n"
        "• If the question expects a Yes/No answer (starts with an auxiliary verb such as "
        "'Is', 'Are', 'Do', 'Does', 'Can', etc.), return exactly 'Yes' or 'No'.\n"
        "• If the question asks for an **object description** "
        "(contains phrases like 'main characteristics', 'key details', "
        "'main visual characteristics', 'describe its appearance', etc.), "
        "return **one concise sentence that begins with the tuple(s) exactly as in the question, "
        "followed by 'is/are ...' and the key visual features**. Example:\n"
        "  [(c7, 0.01, 0.22, 0.33), (c7, 0.21, 0.1, 0.89)] is a white van with a boxy shape ...\n"
        "• For any other open question, return the trimmed sentence with the first letter capitalized.\n"
        "Do NOT add any extra words, headings, or explanations."
    )
    user = HumanMessage(content=f"Question:\n{question}\nModel answer:\n{raw}")
    resp = agent.planner_llm.invoke([sys, user])
    return resp.content.strip()