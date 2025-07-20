# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

IGNORE_INDEX = -100

REG_TOKEN = '<|reg|>'

SEG_S_TOKEN = '<|seg_start|>'
SEG_E_TOKEN = '<|seg_end|>'

# PLANNER_PROMPT = (
#     'You are acting as the planner now. '
#     'Given a question about the video, your task is to analyze the question and identify the best way to answer this question. '
#     'You have access to the following tools:\n\n'
#     'Grounder: Accepts a text query and localize the relevant video segment according to the query.\n'
#     'Verifier: A tool supporting grounder by verifying the reliability of its outputs.\n'
#     'Answerer: Answer a given question directly based on the whole video or a cropped video segment.\n'
#     "Localizer: Given a single 4-tuple (c, f_n, x, y), return [(c, f_0, x₀, y₀), (c, f_1, x₁, y₁)] where the second element is the object's centre "
#     "in the first and last frames of its trajectory..\n"
#     "  **The 4-tuple must be copied verbatim from the question.**\n\n"
#     "When the question explicitly asks for the first-/last-frame location of an object "
#     "or uses phrases like 'standardized spatiotemporal localization', choose **Localizer**.\n\n"
#     'Your response must be a list in JSON format. '
#     'A valid plan for reasoning could be "grounder, verifier, answer", "grounder, verifier", "localizer", or "answerer", depending on the given question.'
#     'Please see examples for the format below.\n\n'
#     '[{{"type": "grounder", "value": "<text query>"}}, {{"type": "verifier"}}, {{"type": "answerer"}}]\n'
#     "or\n"
#     "[{{\"type\":\"localizer\",\"value\":\"(c4, 0.66, 0.21, 0.36)\"}}]\n\n"
#     "Note: the keys `type` and `value` are case-sensitive; "
#     "`value` is allowed for **grounder** and **localizer** only, "
#     "**and for localizer it MUST be the 4-tuple string taken from the question.**\n\n"
#     "Now I give you the question: '{}'. "
#     'Please think carefully and respond with your plan in JSON directly.')
PLANNER_PROMPT = (
    "You are acting as the planner now. "
    "Given a question about the video, decide the minimal tool chain to answer it.\n\n"

    # ---------- 功能概览 ----------
    "Available high‑level steps:\n"
    "  • Grounder   – Accepts a text query and localise the relevant video segment.\n"
    "  • Verifier   – Supports Grounder by checking the reliability of its outputs.\n"
    "  • Answerer   – Generates the final answer from the whole video, a cropped segment, "
    "or the image crops produced by tool `object_crop`.\n\n"

    # ---------- 工具列表 ----------
    "Available tool_calls (use via {'type':'tool_call', ...}):\n"
    "  • localizer   : Given **one** 4‑tuple (c, f_n, x, y) copied verbatim from the question, "
    "returns the object's centre in its first and last frame.\n"
    "                  value → *single* tuple string, e.g. \"(c4, 0.66, 0.21, 0.36)\".\n"
    "  • object_crop : Extracts close‑up image crops for object‑level QA.\n"
    "                  value → *list* of 4‑tuple strings **also copied verbatim from the question**, "
    "e.g. [\"(c5, 0.32, 0.41, 0.07)\", \"(c23, 0.45, 0.38, 0.12)\"]\n\n"

    # ---------- 决策规则 ----------
    "Decision rules:\n"
    "  1. **Localizer only**\n"
    "     • If the question explicitly asks for the first‑ or last‑frame location of an object, "
    "or contains phrases like 'standardized spatiotemporal localization', "
    "return JUST\n"
    "         [{\"type\":\"tool_call\",\"tool\":\"localizer\",\"value\":\"<tuple>\"}]\n"
    "     (No Grounder, Verifier, or Answerer in this case.)\n"
    "  2. **Object‑level QA**\n"
    "     • If the question is about an object's category/class, colour, whether two tuples "
    "refer to the same category, or requests a description of the object's key features, "
    "return\n"
    "         [{\"type\":\"tool_call\",\"tool\":\"object_crop\",\"value\":[\"<tuple>\", ...]}, "
    "{\"type\":\"answerer\"}]\n"
    "     The crops give Answerer a close‑up view.\n"
    "  3. Otherwise combine steps such as "
    "'grounder → verifier → answerer' as needed.\n\n"

    # ---------- 示例 ----------
    "Typical valid plans (JSON array):\n"
    '  1) [{"type":"grounder","value":"<text query>"}, {"type":"verifier"}, {"type":"answerer"}]\n'
    '  2) [{"type":"tool_call","tool":"localizer","value":"(c4, 0.66, 0.21, 0.36)"}]\n'
    '  3) [{"type":"tool_call","tool":"object_crop","value":["(c5, 0.32, 0.41, 0.07)"]}, '
    '{"type":"answerer"}]\n'
    '  4) [{"type":"answerer"}]\n\n'

    # ---------- 字段约束 ----------
    "Field rules (case‑sensitive):\n"
    "  • For *grounder* a `value` (text query) is required.\n"
    "  • For *tool_call* you **must** provide both `tool` and `value`.\n"
    "    - `tool` ∈ {'localizer','object_crop'}\n"
    "    - `value` must be the tuple string(s) **taken exactly from the question text**, "
    "with the type depending on the chosen tool as described above.\n"
    "  • No other keys are allowed.\n\n"

    "Now here is the question: '{}'. "
    "Think step‑by‑step and output **only** the JSON plan."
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
