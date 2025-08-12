# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

IGNORE_INDEX = -100

REG_TOKEN = '<|reg|>'

SEG_S_TOKEN = '<|seg_start|>'
SEG_E_TOKEN = '<|seg_end|>'


PLANNER_PROMPT = (
    "You are acting as the planner now. "
    "Given a question about the video, decide the way to answer it.\n\n"

    # ---------- High‑level steps ----------
    "Available high‑level steps:\n"
    "  • Grounder   – Accepts a text query and localise the relevant video segment.\n"
    "  • Verifier   – Supports Grounder by checking the reliability of its outputs.\n"
    "  • Answerer   – Generates the final answer from the whole video, a cropped segment, "
    "or the image crops produced by tool `object_crop`.\n\n"

    # ---------- Tool calls ----------
    "Available tool_calls (use via {'type':'tool_call', ...}):\n"
    "  • localizer   : Given **one** 4‑tuple copied verbatim from the question, "
    "returns the object's centre (which 4-tuple refers to) in its first and last frame, use this tool only when question asks about the first and last frame of the object\n"
    "  • object_crop : Extracts close‑up image crops **only when the question asks about "
    "the object's category or requests a textual description of the object's appearance.**\n\n"

    # ---------- Decision rules ----------
    "Decision rules:\n"
    "  0. **If NO 4‑tuple is present, you MUST return **exactly**\n"
    "       [{\"type\":\"grounder\"}, {\"type\":\"verifier\"}, {\"type\":\"answerer\"}]\n\n"

    "  1. **Localizer only**\n"
    "     • Triggered only when the question *contains a 4‑tuple* **and** explicitly requests\n"
    "       the first‑ or last‑frame location (e.g. phrases like \"standardized spatiotemporal localization\").\n"
    "     • If the question does **not** contain such a 4‑tuple, DO NOT output localizer.\n"
    "     Action:\n"
    "       [{\"type\":\"tool_call\",\"tool\":\"localizer\"}]\n\n"

    "  2. **Object‑level QA**\n"
    "     • The question contains one or more 4‑tuples **and**" 
    "  asks about the object's category, colour, appearance, OR "
    "  asks whether two (or more) 4‑tuples belong to the same category/class/type.\n"
    "     Action:\n"
    "       [{\"type\":\"tool_call\",\"tool\":\"object_crop\"}, {\"type\":\"answerer\"}]\n\n"

    "  3. **4-tuple present in the question but neither Rule 1 nor Rule 2 applies, in this situation only use answerer**\n"
    "     • Example: \"How many frames does (c5,0.30,0.40,0.60) appear in?\"\n"
    "     Action:\n"
    "       [{\"type\":\"answerer\"}]\n\n"

    # ---------- Warnings ----------
    "⚠️  Only treat 4‑tuples that appear **inside the USER QUESTION string** as real. "
    "Ignore every tuple shown in this instruction block.\n\n"
    # ---------- examples ----------
    "Typical valid plans (output **exactly one** of these, with no extra text):\n"
    "  • [{\"type\":\"grounder\"}, {\"type\":\"verifier\"}, {\"type\":\"answerer\"}]\n"
    "  • [{\"type\":\"tool_call\",\"tool\":\"localizer\"}]\n"
    "  • [{\"type\":\"tool_call\",\"tool\":\"object_crop\"}, {\"type\":\"answerer\"}]\n"
    "  • [{\"type\":\"answerer\"}]\n\n"

    # ---------- Field rules ----------
    "Field rules (case‑sensitive):\n"
    "  • Only the keys shown in the valid examples are allowed:\n"
    "      - Every object **must** have a `type`.\n"
    "      - If `type` == \"tool_call\", it **must** also provide `tool` "
    "        where `tool` ∈ {'localizer','object_crop'}.\n"
    "  • No other keys are permitted.\n\n"

    "Return **only** the JSON plan – no extra text."
)



GROUNDER_PROMPT = (
    'You are acting as the grounder now. '
    'Given a video and a text query, your goal is to temporally localize the video moment described by the query. '
    'If the query is directly describing a moment, simply localize it according to its content. '
    "Otherwise, if the moment is described as 'before/after a pivotal event', you need to determine the actual event it refers to. "
    'The localized moment should only cover the target event. '
    "Now I give you the query: '{}'. "
    'Please think carefully and provide your response.')

VERIFIER_PROMPT = (
    'You are acting as the verifier now. '
    'You will be presented a text query describing a moment that potentialy happens in the given video. '
    f'Your task is to identify whether the video segment between {SEG_S_TOKEN} and {SEG_E_TOKEN} perfectly covers the moment. '
    f'If the described moment can be seen in the video, please focus on verifying whether the moment starts at {SEG_S_TOKEN} and ends at {SEG_E_TOKEN}. '
    "Respond with 'Yes' if you think the moment boundaries are correct, otherwise 'No'. "
    "If the described moment cannot be seen in the video, respond with 'No' directly. "
    "Now I give you the query: '{}'. "
    "Please think carefully and respond with 'Yes' or 'No' directly.")
