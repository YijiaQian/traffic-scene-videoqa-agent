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


# PLANNER_PROMPT = (
#     "You are acting as the planner now. "
#     "Given a question about the video, decide the minimal tool chain to answer it.\n\n"

#     # ---------- 功能概览 ----------
#     "Available high‑level steps:\n"
#     "  • Grounder   – Accepts a text query and localise the relevant video segment.\n"
#     "  • Verifier   – Supports Grounder by checking the reliability of its outputs.\n"
#     "  • Answerer   – Generates the final answer from the whole video, a cropped segment, "
#     "or the image crops produced by tool `object_crop`.\n\n"

#     # ---------- 工具列表 ----------
#     "Available tool_calls (use via {{'type':'tool_call', ...}}):\n"
#     "  • localizer   : Given **one** 4‑tuple (c, f_n, x, y) copied verbatim from the question, "
#     "returns the object's centre in its first and last frame.\n"
#     "                  value → *single* tuple string, e.g. \"(c4, 0.66, 0.21, 0.36)\".\n"
#     "  • object_crop : Extracts close‑up image crops for object‑level QA.\n"
#     "                  value → *list* of 4‑tuple strings **also copied verbatim from the question**, "
#     "e.g. [\"(c5, 0.32, 0.41, 0.07)\", \"(c23, 0.45, 0.38, 0.12)\"]\n\n"

#     # ---------- 决策规则 ----------
#     "Decision rules:\n"
#     "  1. **Localizer only**\n"
#     "     - If (and only if) the question **contains a 4‑tuple (c, f_n, x, y)** *and* explicitly asks for the first‑ or last‑frame location of an object, "
#     "       or contains phrases like 'standardized spatiotemporal localization'.\n"
#     "     - **If the question text does NOT contain such a 4‑tuple, you MUST NOT output localizer.**\n"
#     "     Action (return JUST):\n"
#     "         [{{\"type\":\"tool_call\",\"tool\":\"localizer\",\"value\":\"<tuple>\"}}]\n"
#     "     (No Grounder, Verifier, or Answerer in this case.)\n"
#     "  2. Object‑level QA\n"
#     "     - The question contains one or more 4‑tuples (c, f_n, x, y), **and** asks about\n"
#     "       the object's category / class / colour, whether two tuples refer to the same\n"
#     "       category, or requests a textual description of key features.\n"
#     "     Action:\n"
#     "         [{{\"type\":\"tool_call\",\"tool\":\"object_crop\",\"value\":[\"<tuple>\", ...]}}, "
#     "{{\"type\":\"answerer\"}}]\n"
#     "     The close‑up crops help Answerer focus on the object.\n"
#     "  3. Otherwise combine steps such as "
#     "'grounder → verifier → answerer' as needed.\n\n"

#     # ---------- 示例 ----------
#     "Typical valid plans (JSON array):\n"
#     '  1) [{{"type":"grounder","value":"<text query>"}}, {{"type":"verifier"}}, {{"type":"answerer"}}]\n'
#     '  2) [{{"type":"tool_call","tool":"localizer","value":"(c4, 0.66, 0.21, 0.36)"}}]\n'
#     '  3) [{{"type":"tool_call","tool":"object_crop","value":["(c5, 0.32, 0.41, 0.07)"]}}, '
#     '{{"type":"answerer"}}]\n'
#     '  4) [{{"type":"answerer"}}]\n\n'

#     # ---------- 字段约束 ----------
#     "Field rules (case‑sensitive):\n"
#     "  • For *grounder* a `value` (text query) is required.\n"
#     "  • For *tool_call* you **must** provide both `tool` and `value`.\n"
#     "    - `tool` ∈ {{'localizer','object_crop'}}\n"
#     "    - `value` must be the tuple string(s) **taken exactly from the question text**, "
#     "with the type depending on the chosen tool as described above.\n"
#     "  • No other keys are allowed.\n\n"

#     "Now here is the question: '{}'. "
#     "Think step‑by‑step and output **only** the JSON plan."
# )


# PLANNER_PROMPT = (
#     "You are the planner. Given a video‑QA question, output a JSON **array** of steps.\n"
#     "Available steps:\n"
#     "  grounder(text)   → localise segment by text query\n"
#     "  verifier         → check reliability of grounder result\n"
#     "  answerer         → answer from full / cropped video\n"
#     "  tool_call(localizer, tuple)     → return first & last frame centres\n"
#     "  tool_call(object_crop, [tuple]) → return close‑up image crops\n\n"
#     "Rules:\n"
#     "1. If question **contains a 4‑tuple** AND asks first/last‑frame location ⇒ "
#     "[tool_call(localizer, tuple)] ONLY.\n"
#     "2. If question **contains 4‑tuple(s)** AND asks category / colour / same‑class / description ⇒ "
#     "[tool_call(object_crop, [tuple]), answerer].\n"
#     "3. Else start with grounder; add verifier; finish with answerer.\n"
#     "4. Do NOT output localizer/object_crop when NO tuple is present.\n\n"
#     "5. If you output localizer, its `value` must MATCH the 4‑tuple pattern"
#     "(c<digits>,<float>,<float>,<float>) exactly; otherwise the plan is invalid."
#     "Examples:\n"
#     "  Q: 'Do you detect any cars in the traffic video?'\n"
#     "     → [{{\"type\":\"grounder\",\"value\":\"Do you detect any cars in the traffic video?\"}}, {{\"type\":\"answerer\"}}]\n"
#     "  Q: 'When does the car stop?'\n"
#     "     → [{{\"type\":\"grounder\",\"value\":\"When does the car stop?\"}}, {{\"type\":\"verifier\"}}, {{\"type\":\"answerer\"}}]\n"
#     "  Q: 'Can you find (cX,f,x,y) in the traffic video and provide the standardized spatiotemporal localization for both the first and last frames it appears in?'\n"
#     "     → [{{\"type\":\"tool_call\",\"tool\":\"localizer\",\"value\":\"(cX,f,x,y)\"}}]\n"
#     "  Q: 'Which class does (cX,f,x,y) belong to?'\n"
#     "     → [{{\"type\":\"tool_call\",\"tool\":\"object_crop\",\"value\":[\"(cX,f,x,y)\"]}},"
#     " {{\"type\":\"answerer\"}}]\n\n"
#     "Now comes the Question below: ''\n"
#     "Return JSON only."
# )

# PLANNER_PROMPT = (
#     "You are acting as the planner now. "
#     "Given a question about the video, decide the minimal tool chain to answer it.\n\n"

#     # ---------- 功能概览 ----------
#     "Available high‑level steps:\n"
#     "  • Grounder   – Accepts a text query and localise the relevant video segment.\n"
#     "  • Verifier   – Supports Grounder by checking the reliability of its outputs.\n"
#     "  • Answerer   – Generates the final answer from the whole video, a cropped segment, "
#     "or the image crops produced by tool `object_crop`.\n\n"

#     # ---------- 工具列表 ----------
#     "Available tool_calls (use via {'type':'tool_call', ...}):\n"
#     "  • localizer   : Given **one** 4‑tuple (c, f_n, x, y) copied verbatim from the question, "
#     "returns the object's centre in its first and last frame.\n"
#     "                  value → *single* tuple string, e.g. \"(c, f_n, x, y)\".\n"
#     "  • object_crop : Extracts close‑up image crops for object‑level QA.\n"
#     "                  value → *list* of 4‑tuple strings **also copied verbatim from the question**, "
#     "e.g. [\"(c, f_n, x, y)\", \"(c, f_n, x, y)\"]\n\n"

#     # ---------- 决策规则 ----------
#     "Decision rules:\n"
#     "  1. **Localizer only**\n"
#     "     - If (and only if) the question **contains a 4‑tuple (c, f_n, x, y)** *and* explicitly asks for the first‑ or last‑frame location of an object, "
#     "       or contains phrases like 'standardized spatiotemporal localization'.\n"
#     "     - **If the question text does NOT contain such a 4‑tuple, you MUST NOT output localizer.**\n"
#     "     Action (return JUST):\n"
#     "         [{\"type\":\"tool_call\",\"tool\":\"localizer\",\"value\":\"<tuple>\"}]\n"
#     "     (No Grounder, Verifier, or Answerer in this case.)\n"
#     "  2. Object‑level QA\n"
#     "     - The question contains one or more 4‑tuples (c, f_n, x, y), **and** asks about\n"
#     "       the object's category / class / colour, whether two tuples refer to the same\n"
#     "       category, or requests a textual description of key features.\n"
#     "     Action:\n"
#     "         [{\"type\":\"tool_call\",\"tool\":\"object_crop\",\"value\":[\"<tuple>\", ...]}, "
#     "{\"type\":\"answerer\"}]\n"
#     "     The close‑up crops help Answerer focus on the object.\n"
#     "  3. Otherwise combine steps such as "
#     "'grounder → verifier → answerer' as needed.\n\n"

#     # ---------- 示例 ----------
#     "Typical valid plans (JSON array):\n"
#     '  1) [{"type":"grounder","value":"<text query>"}, {"type":"verifier"}, {"type":"answerer"}]\n'
#     '  2) [{"type":"tool_call","tool":"localizer","value":"(c, f_n, x, y)"}]\n'
#     '  3) [{"type":"tool_call","tool":"object_crop","value":["(c, f_n, x, y)"]}, '
#     '{"type":"answerer"}]\n'
#     '  4) [{"type":"answerer"}]\n\n'

#     # ---------- 字段约束 ----------
#     "Field rules (case‑sensitive):\n"
#     "  • For *grounder* a `value` (text query) is required.\n"
#     "  • For *tool_call* you **must** provide both `tool` and `value`.\n"
#     "    - `tool` ∈ {'localizer','object_crop'}\n"
#     "    - `value` must be the tuple string(s) **taken exactly from the question text**, "
#     "with the type depending on the chosen tool as described above.\n"
#     "  • No other keys are allowed.\n\n"

#     "Now comes the Question below."
#     "Think step‑by‑step and output **only** the JSON plan."
# )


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
