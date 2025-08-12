# coding: utf-8
"""
Enhanced TumTrafficDataset
--------------------------
* Support **multiple (id, nf, x, y)** tuples in a single question.
* Keeps backward‑compatible single‑object keys (`object_id`, `time_frac`, …) **and**
  new `objects` list with all tuples.
* Refined OPTION_PATTERN to tolerate uppercase words inside option text.
"""

import json
import re
from typing import List, Dict, Any

import nncore
from torch.utils.data import Dataset

from videomind.dataset.hybrid import DATASETS
from videomind.utils.parser import parse_query, parse_question

# ----------- regex helpers -----------------------------------------------------
# (cID, nf, x, y) —— allow arbitrary whitespace or brackets on both sides
OBJ_PATTERN = re.compile(r"\(\s*(c\d+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\)")

# Option: letter + dot + space + text, text allows uppercase, but must not conflict with next option pattern
OPTION_PATTERN = re.compile(
    r"([A-Z])\.\s*([^A-Z](?:.*?[^A-Z])?)(?=\s+[A-Z]\.\s|$)",
    re.DOTALL,
)

# ------------------------------------------------------------------------------
@DATASETS.register(name="tumtraffic")
class TumTrafficDataset(Dataset):
    """TUM‑Traffic QA dataset wrapper (test split only)."""

    DATA_ROOT = "/workspace/data"
    #JSON_FILE = "/workspace/data/test.json"
    JSON_FILE = "/workspace/data/TUMTraf_ViedeoQAs_complete.json"
    VIDEO_SUBDIR = "raw_videos"

    @classmethod
    def load_annos(cls, split: str = "test") -> List[Dict[str, Any]]:
        if split != "test":
            raise ValueError("TumTrafficDataset only supports test split")

        items = nncore.load(cls.JSON_FILE)  # list[dict], cls.JSON_FILE refers to the class variable JSON_FILE, not an instance attribute. Using cls allows the method to be used in the base class and inherited in subclasses, automatically getting the subclass's own JSON_FILE.
        annos: List[Dict[str, Any]] = []

        for item in items:
            # basic paths / tags -------------------------------------------------
            item_id = item["id"]
            vid_name = item["video"]
            video_path = nncore.join(cls.DATA_ROOT, cls.VIDEO_SUBDIR, vid_name)
            qa_type = item["type"]
            # task_name = QA_TYPE_MAP.get(qa_type, qa_type) # e.g., Existence field
            task_name = qa_type
            # -------- conversation -------------------------------------------
            human_msgs = [c["value"] for c in item["conversations"] if c["from"] == "human"]
            gpt_msgs = [c["value"] for c in item["conversations"] if c["from"] == "gpt"]

            question_raw = human_msgs[0].replace("<image>\n", "").strip()
            answer_raw = gpt_msgs[0].strip() if gpt_msgs else None

            anno: Dict[str, Any] = {
                "id": item_id,
                "source": "tumtraffic",
                "data_type": "multimodal",
                "video_path": video_path,
                "task": task_name,
                "query": parse_query(question_raw),
                "question_raw": question_raw,
                "answer_raw": answer_raw,
            }

            # -------- object tuples extraction -------------------------------
            obj_matches = list(OBJ_PATTERN.finditer(question_raw))
            if obj_matches:
                objects = []
                for m in obj_matches:
                    objects.append(
                        {
                            "object_id": m.group(1),
                            "time_frac": float(m.group(2)),
                            "x_frac": float(m.group(3)),
                            "y_frac": float(m.group(4)),
                        }
                    )
                # store full list + first item (legacy keys)
                anno["objects"] = objects
                anno.update(objects[0])  # backwards compatibility

            # -------- MCQ detection ------------------------------------------
            is_mcq = "options:" in question_raw.lower() or OPTION_PATTERN.search(question_raw)

            if is_mcq:
                # split at first "Option(s):"
                parts = re.split(r"[Oo]ptions?:", question_raw, maxsplit=1)
                q_text = parts[0].strip()
                opts_text = parts[1].strip() if len(parts) == 2 else question_raw

                # extract A/B/C…
                options = [m.group(2).strip() for m in OPTION_PATTERN.finditer(opts_text)]
                anno["options"] = options
                anno["question"] = parse_question(q_text)

                # answer letter / text -------------------------------------
                if answer_raw:
                    m = re.match(r"^([A-Z])\.?\s*(.*)$", answer_raw)
                    if m:
                        letter, text = m.group(1), m.group(2).strip() or None
                        anno["ans"] = letter # for MCQ answer letter
                        anno["answer"] = text if text else options[ord(letter) - 65] # MCQ option text
                    else:
                        anno["answer"] = answer_raw
            else:
                # direct QA --------------------------------------------------
                anno["question"] = parse_question(question_raw)
                if answer_raw:
                    anno["answer"] = answer_raw

            annos.append(anno)
        return annos
