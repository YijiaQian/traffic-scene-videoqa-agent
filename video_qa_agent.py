# video_qa_agent.py
import json
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
# Import tool functions
from tools.memorybank_tool import memorybank_tool
from tools.grounder_tool import grounder_tool
from tools.verifier_tool import verifier_tool
from tools.localizer_tool import localizer_tool
from tools.object_crop_tool import object_crop_tool
from tools.answerer_tool import answerer_tool

from Yolo.utils_memory import get_mb
from videomind.model.builder import build_model
from videomind.utils.io import get_duration
from Yolo.annotate_video_segment import annotate_video_segment
import torch
from langchain_core.messages import SystemMessage, HumanMessage
class VideoQAAgent:
    def __init__(self,
                 video_path,
                 json_folder,
                 base_model_path,
                 grounder_adapter=None,
                 verifier_adapter=None,
                 device="cuda",
                 num_threads=1):
        # Video information
        self.video_path = video_path
        self.json_folder = json_folder

        self.device = device
        self.num_threads = num_threads
        if video_path:                        
            self.duration     = get_duration(video_path, num_threads=num_threads)
            self.memory_bank  = get_mb(video_path, json_folder)
        else:
            self.duration     = None
            self.memory_bank  = None
        # Load the multi-modal QA model and its processor (e.g., Qwen-2VL or similar) and adapters
        self.model, self.processor = build_model(base_model_path, device=device)
        self.model = self.model.to(dtype=torch.float16, device=self.device)
        if grounder_adapter:
            self.model.load_adapter(grounder_adapter, adapter_name="grounder")
        if verifier_adapter:
            self.model.load_adapter(verifier_adapter, adapter_name="verifier")
        # We will use the same model for grounder, verifier, answerer by switching adapters
        self.grounder_model  = self.model
        self.verifier_model  = self.model
        self.answerer_model  = self.model
        # Planner LLM (GPT-4 or GPT-4o-mini) for tool planning
        self.planner_llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0.2)
        # Context for sharing data between tools
        self.context = {}
        self.crops_output_dir = "/workspace/VideoMind/outputs_2b/outputs_crops"  # directory to save object crops
        self.current_question = None  # store question text for verifier context
        # Prepare planner prompt template describing available tools and usage guidelines
        self.tool_description = (
            "You are an expert video-QA planner.\n"
            "Your task is to return, in **valid JSON only**, a minimal list of tool calls needed to answer the question.\n"
            "\n"
            "────────────────  TOOLS & ARGUMENT SCHEMA  ────────────────\n"
            "1. MemoryBank\n"
            "   • use when the question contains one or more 4-tuples like '(c14, 0.50, 0.09, 0.23)'\n"
            "   • args = {\"tuples\": [\"<tuple-str>\", …]}\n"
            "\n"
            "2. Grounder\n"
            "   • use to find relevant segment(s) when the question gives **no** object tuple\n"
            "   • args = {\"question\": \"<full question text>\"}\n"
            "\n"
            "3. Verifier\n"
            "   • use only if Grounder produced multiple candidate segments\n"
            "   • args = {}   (no arguments)\n"
            "\n"
            "4. Localizer\n"
            "   • use when the question asks for the **first & last frame location** of an object\n"
            "   • args = {\"tuple\": \"<single tuple-str>\"}\n"
            "   • Localizer already gives the final coordinate list, so no Answerer afterwards\n"
            "\n"
            "5. ObjectCrop\n"
            "   • use for object-class / object-description / comparison questions that need close-ups\n"
            "   • args = {\"object_ids\": [\"c5\", \"c23\", …]}  # alias IDs only (no parentheses)\n"
            "\n"
            "6. Answerer\n"
            "   • always the final step (except when Localizer answers directly)\n"
            "   • args = {\"question\": \"<entire question text — include options if it is a multiple-choice item>\"}\n"
            "\n"
            "────────────────────  OUTPUT FORMAT  ────────────────────\n"
            "[\n"
            "  {\"tool\": \"<tool name>\", \"args\": { … }},\n"
            "  …\n"
            "]\n"
            "Return **only** the JSON list; no comments or extra keys.\n"
            "\n"
            "there are only 4 types of questions and 4 corresponding tool chains"
            "──────────────  EXAMPLES (follow strictly)  ──────────────\n"
            "# Q1 – object description \n"
            "Question: What are the main visual characteristics of (c14, 0.5, 0.09, 0.23)?\n"
            "Plan:\n"
            "[\n"
            "  {\"tool\":\"MemoryBank\", \"args\":{\"tuples\":[\"(c14, 0.5, 0.09, 0.23)\"]}},\n"
            "  {\"tool\":\"ObjectCrop\", \"args\":{\"object_ids\":[\"c14\"]}},\n"
            "  {\"tool\":\"Answerer\",  \"args\":{\"question\":\"What are the main visual characteristics of (c14, 0.5, 0.09, 0.23)?\"}}\n"
            "]\n"
            "\n"
            "# Q2 – specific class identification or comparison of 2 classes \n"
            "Question: What is the specific class of [(c10, 0.05, 0.97, 0.34), (c10, 0.22, 0.07, 0.18)]? Please select the correct answer from the following options: A. c10 is a truck B. c10 is a car C. c10 is a bicycle D. c10 is a pedestrian\n"
            "Plan:\n"
            "[\n"
            "  {\"tool\": \"MemoryBank\", \"args\": {\"tuples\": [\"(c10, 0.05, 0.97, 0.34)\", \"(c10, 0.22, 0.07, 0.18)\"]}},\n"
            "  {\"tool\":\"ObjectCrop\", \"args\":{\"object_ids\":[\"c10\"]}},\n"
            "  {\"tool\": \"Answerer\", \"args\": {\"question\": \"What is the specific class of [(c10, 0.05, 0.97, 0.34), (c10, 0.22, 0.07, 0.18)]? Please select the correct answer from the following options: A. c10 is a truck B. c10 is a car C. c10 is a bicycle D. c10 is a pedestrian\"}}\n"
            "]\n"
            "\n"
            "# Q3 – questions without tuples\n"
            "Question: How many cars are in the video?\n"
            "Plan:\n"
            "[\n"
            "  {\"tool\":\"Grounder\", \"args\":{\"question\":\"How many cars are in the video?\"}},\n"
            "  {\"tool\":\"Verifier\", \"args\":{}},\n"
            "  {\"tool\":\"Answerer\", \"args\":{\"question\":\"How many cars are in the video?\"}}\n"
            "]\n"
            "\n"
            "# Q4 – first & last frame spatial temporal localisation\n"
            "Question: Can you find [(c18, 0.86, 0.85, 0.43)] in the traffic video and provide the standardized spatiotemporal localization for both the first and last frames it appears in?\n"
            "Plan:\n"
            "[\n"
            "{\"tool\":\"MemoryBank\", \"args\":{\"tuples\":[\"(c18, 0.86, 0.85, 0.43)\"]}},\n"
            "  {\"tool\":\"Localizer\", \"args\":{\"tuple\":\"(c18, 0.86, 0.85, 0.43)\"}}\n"
            "]\n"
            "# Q5 - other questions with tuples"
            "Question: How many times does [(c18, 0.86, 0.85, 0.43)] appear in the video?\n"
            "Plan:\n"
            "[\n"
            "  {\"tool\":\"MemoryBank\", \"args\":{\"tuples\":[\"(c18, 0.86, 0.85, 0.43)\"]}},\n"
            "  {\"tool\":\"Answerer\",  \"args\":{\"question\":\"What are the main visual characteristics of (c18, 0.86, 0.85, 0.43)?\"}}\n"
            "]\n"
        )
        self.planner_prompt = PromptTemplate.from_template("{tool_desc}\nQuestion: {question}\nPlan:") 

    def fork_for_video(self, video_path, json_folder):
        # Copy a shallow copy of the current object (share model / processor / planner)
        import copy
        new_agent = copy.copy(self)
        # Update video-related information
        new_agent.video_path   = video_path
        new_agent.json_folder  = json_folder
        new_agent.duration     = get_duration(video_path, num_threads=self.num_threads)
        new_agent.memory_bank  = get_mb(video_path, json_folder)
        # Clear context
        new_agent.context      = {}
        return new_agent    

    def plan(self, question):
        """Use GPT-4 to generate a JSON plan of tool actions for the given question."""
        self.current_question = question  # store the question
        messages = [
            SystemMessage(content=self.tool_description),
            HumanMessage(content=f"Question: {question}\nProvide a step-by-step plan in JSON.")
        ]
        ai_msg    = self.planner_llm.invoke(messages)   # invoke returns AIMessage
        plan_text = ai_msg.content.strip()
        try:
            plan = json.loads(plan_text)
        except json.JSONDecodeError:
            # Attempt to extract JSON if extra text present
            import re
            match = re.search(r'(\{.*\}|\[.*\])', plan_text, flags=re.DOTALL)
            if match:
                plan = json.loads(match.group(0))
            else:
                raise ValueError("Planner output not valid JSON:\n" + plan_text)
        # Ensure plan is a list of actions (wrap single dict in list if needed)
        if isinstance(plan, dict):
            plan = [plan]
        return plan

    def execute_plan(self, plan):
        """Execute the given plan (list of tool actions) sequentially and return the final answer or result."""
        self.context.clear()  # reset context for a new question
        result = None
        for action in plan:
            tool_name = action.get("tool")
            args = action.get("args", {})
            if not tool_name:
                continue
            tool = tool_name.lower()
            if tool == "memorybank":
                result = memorybank_tool(self, **args)
            elif tool == "grounder":
                # Grounder expects the question text as input
                result = grounder_tool(self, **args)
            elif tool == "verifier":
                result = verifier_tool(self)
            elif tool == "localizer":
                result = localizer_tool(self, **args)
                # Localizer directly provides the answer (coordinates), so we can return immediately
                return result
            elif tool == "objectcrop":
                result = object_crop_tool(self, **args)
            elif tool == "answerer":
                result = answerer_tool(self, **args)
            else:
                raise ValueError(f"Unknown tool: {tool_name}")
        return result

    def answer_question(self, question):
        """Generate an answer for the given question by planning and executing the necessary tools."""
        plan = self.plan(question)
        answer = self.execute_plan(plan)
        return plan,answer
