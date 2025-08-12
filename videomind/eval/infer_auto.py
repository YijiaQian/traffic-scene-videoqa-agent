# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

import argparse
import copy
import json
from contextlib import nullcontext

import nncore
import torch
import re, json
from videomind.constants import GROUNDER_PROMPT, PLANNER_PROMPT, VERIFIER_PROMPT
from videomind.dataset.hybrid import DATASETS
from videomind.dataset.utils import process_vision_info
from videomind.model.builder import build_model
from videomind.utils.io import get_duration, load_subtitle
from videomind.utils.parser import parse_query, parse_span
from Yolo.memory_bank import MemoryBank
from Yolo.utils_memory import get_mb  
import re
from Yolo.annotate_video_segment import annotate_video_segment
from tools.localizer import locate_first_last
from Yolo.extract_crops import extract_object_crops
# video2mb = {}                          # cache

# ---------- Regex: extract (c??, f_n, x, y) ----------
TUPLE_PAT = re.compile(
    r'\(\s*c(\d+)?\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\)', re.I
)

YESNO_VERBS = {
    'is', 'are', 'am', 'was', 'were',
    'do', 'does', 'did',
    'have', 'has', 'had',
    'can', 'could', 'will', 'would',
    'shall', 'should', 'may', 'might', 'must', "doesn't", "isn't", "aren't"
}

TUPLE_GUIDE = (
    "Format note: In TUMTraffic-VideoQA, an object's position in a frame is "
    "denoted by a 4-tuple **(c, f_n, x, y)** where\n"
    "- c  : unique track id\n"
    "- f_n: normalised frame index\n"
    "- x,y: normalised bbox-centre coordinates\n"
)

OBJ_LEVEL_PATTERNS = (
    # ---------- Class‑Easy ----------
    "which class",                       # Which class does (c?)
    "what category",                     # What category is ...
    "classification of",                 # What is the classification of ...
    "how is",                            # How is (c?) categorized / classified
    "categorized",                       # … categorized?
    "class label",                       # class label can be given …
    "specific class",                    # specific class of …
    "classified",                        # How is (c?) classified?
    "category classification",           # category classification of …
    "what type of object",               # What type of object is …
    "what type is", 
    "category",
    "class",                     # What type is …

    # ---------- Class‑Hard (same‑class / same‑category checks) ----------
    "same type",                         # Are … of the same type?
    "same category",                     # belong to the same category
    "same class",                        # share the same class
    "same class category",               # in the same class category
    "classes identical",                 # classes … identical?
    "classes match",                     # classes … match?
    "belong to the same category",       # explicit phrase
    "share the same class",              # explicit phrase
    "identical class",                   # the classes … identical?
)

FORMAT_GUIDE = (
    "For object‑description questions, reply in **one or two sentences** that "
    "starts with the 4‑tuple exactly as it appears, followed by 'is/are …' "
    "and a concise description of key visual features of the object.\n"
    "Example 1:\n"
    '  "[(c14, 0.5, 0.09, 0.23), (c14, 0.87, 0.6, 0.01)] is a bus featuring '
    'a green and white color scheme. It has a distinctive design with a prominent green roof and blue accents along the lower body. The vehicle includes large windows, allowing for visibility inside."\n'
  
)

# ---------- Keywords for object description (caption) ----------
DESC_PATTERNS = (
    # The five core template keywords you provided
    "main features of",          # What are the main features of …
    "key details of",            # key details of …
    "main visual characteristics of",
    "main characteristics of",
    "distinguishing features of",

    # Optional general terms to improve recall
    "describe its appearance",
    "visual description of",
)

def is_object_level_question(q: str) -> bool:
    ql = q.lower()
    return any(p in ql for p in OBJ_LEVEL_PATTERNS) and bool(find_tuples(q))

def is_object_description_question(q: str) -> bool:
    """
    Determine if this is an "object description / caption" question:
      1) At least one 4-tuple appears in the question; and
      2) The sentence contains a keyword from DESC_PATTERNS
    """
    ql = q.lower()
    has_tuple = bool(find_tuples(q))
    has_desc  = any(p in ql for p in DESC_PATTERNS)
    return has_tuple and has_desc
    
def is_first_last_query(q: str) -> bool:
    """
    Determine if the question is asking for "first/last frame spatiotemporal localization".
    Satisfy all 4 keywords:
        first & last & frame and (spatiotemporal | location | localization | position)
    """
    q = q.lower()
    return (
        'first' in q and
        ('last' in q or 'final' in q) and
        'frame' in q and
        any(k in q for k in ('spatiotemporal', 'location', 'localization',
                             'localisation', 'position'))
    )

def find_tuples(text: str):
    """return list[(c|None, f_n, x, y)]"""
    tuples = []
    for m in TUPLE_PAT.finditer(text or ""):
        c, f_n, x, y = m.groups() # Extract c, f_n, x, y; here c refers to the number after c matched by regex
        tuples.append((c, float(f_n), float(x), float(y)))
    return tuples

def extract_tuples(src_text: str | None) -> list[tuple[str | None, float, float, float]]:
    """
    Extract a list of (c, f_n, x, y) 4-tuples from any text using regex.
    Functionally the same as find_tuples, but more tolerant; only use this interface going forward.
    """
    if not src_text:
        return []
    return find_tuples(src_text)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset')
    parser.add_argument('--pred_path')
    parser.add_argument('--json_folder', default='/workspace/VideoMind/memorybank')
    parser.add_argument('--model_gnd_path')
    parser.add_argument('--model_ver_path')
    parser.add_argument('--model_pla_path')
    parser.add_argument('--model_ans_path')
    parser.add_argument('--split', default='test', choices=['train', 'valid', 'test'])
    parser.add_argument('--style', default='mcq', choices=['mcq', 'options', 'direct'])
    parser.add_argument('--use_subtitle', action='store_true')
    parser.add_argument('--auto_rephrasing', action='store_true')
    parser.add_argument('--auto_planning', action='store_true')
    parser.add_argument('--num_threads', type=int, default=1)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--chunk', type=int, default=1)
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--max_videos', type=int, default=0, # 0 = no limit
                        help='Only evaluate samples from the first N unique videos')
    parser.add_argument('--enable_object_crops', action='store_true',
                        help='Use MemoryBank object crops for object-level QA when Planner requests or heuristics detect.')
    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = parse_args()
    torch.backends.cuda.enable_flash_sdp(True)
    if args.chunk > 1:
        pred_path = nncore.join(args.pred_path, f'output_{args.index}.json')
    else:
        pred_path = nncore.join(args.pred_path, 'output.json')

    print(f'Dataset: {args.dataset}({args.split}) Chunk: {args.chunk} Index: {args.index} Output Path: {pred_path}')

    # NOTE:
    # 1. grounder is always true so no need to store
    # 2. answerer would always be used (when set to false, the base model would be used as the answerer)
    adapter_state = dict(planner=False, verifier=False, answerer=False) # Initialize adapter_state dict, planner, verifier, answerer all set to False by default

    print('Initializing role *grounder*')
    model, processor = build_model(args.model_gnd_path, device=args.device)
    model = model.to(dtype=torch.float16)
    device = next(model.parameters()).device # Get the device where model parameters are located

    if args.model_pla_path is not None:
        adapter_path = nncore.join(args.model_pla_path, 'planner')
        if nncore.is_dir(adapter_path):
            print('Initializing role *planner*')
            model.load_adapter(adapter_path, adapter_name='planner')
            adapter_state['planner'] = True

    if args.model_ver_path is not None:
        adapter_path = nncore.join(args.model_ver_path, 'verifier')
        if nncore.is_dir(adapter_path):
            print('Initializing role *verifier*')
            model.load_adapter(adapter_path, adapter_name='verifier')
            adapter_state['verifier'] = True

    if args.model_ans_path is not None:
        adapter_path = nncore.join(args.model_ans_path, 'answerer')
        if nncore.is_dir(adapter_path):
            print('Initializing role *answerer*')
            model.load_adapter(adapter_path, adapter_name='answerer')
            adapter_state['answerer'] = True

    annos = DATASETS.get(args.dataset).load_annos(split=args.split) # annos is a list containing all sample annotations, including video path, question, options, answer, etc.
    annos = [annos[i::args.chunk] for i in range(args.chunk)][args.index]
    if args.max_videos > 0:
        seen, filtered = set(), []
    for a in annos:
        item_id = a['id']
        vid = a['video_path']
        if vid not in seen:
            if len(seen) == args.max_videos:
                break                    # Already have N videos → exit loop
            seen.add(vid)
        filtered.append(a)
    annos = filtered
    print(f'>> Keeping {len(seen)} videos, {len(annos)} QA samples')

    dumps = []
    with torch.inference_mode():
        for i in nncore.ProgressBar(range(len(annos))):
            anno = copy.deepcopy(annos[i])
            dump = copy.deepcopy(annos[i]) # dump is a dict containing the current sample's prediction results, including agents, predicted timestamps, confidence, predicted segments, etc.

            video_path, duration, span = anno['video_path'], anno.get('duration'), anno.get('span')

            if duration is None:
                duration = get_duration(video_path, num_threads=args.num_threads) # Get video duration; num_threads is the number of threads, default is 1, can be set according to the number of CPU cores
                dump['duration'] = duration
                print(f"\nThe length of the video is {duration}s")

            print()
            print(video_path)
            print(duration)

            do_answering = 'question' in anno
            is_mcq = 'options' in anno          # If options exist, this is True; used later when constructing the prompt
            if do_answering:
                question, options, ans = anno['question'], anno.get('options'), anno.get('ans') # Get question, options, answer
                first_word = question.strip().split()[0].lower()
                if is_mcq and args.style in ('mcq', 'options'):
                    prompt = question + '\nOptions:'
                    for idx, opt in enumerate(options):
                        prompt += f"\n({chr(ord('A') + idx)}) {opt.capitalize()}"
                    prompt += '\nPlease only give the best option.'
                    print(prompt)
                    print(options)
                    print('correct answer:', ans)
                elif first_word in YESNO_VERBS:
                    prompt = question
                    prompt += (
                        "\nPlease only answer with 'Yes' or 'No' "
                    )  # Appended later, i.e., let the model answer Yes or No first, then explain the reason (the reason is not scored)
                    print(prompt)
                    print('correct answer:', anno['answer'])
                else:
                    prompt = question
                    print(prompt)
                    print('correct answer:', anno['answer'])
                # print(prompt)
                # print(options)
                # print(ans)
            else:
                question = anno['query']
                print(question)

            # do grounding by default
            do_grounding = True

            # initialize grounding query as question
            query = question
            
            # initialize agent list
            dump['agents'] = []
            # ---------- INSERT START -------------------------------------
            ### ==== MemoryBank retrieval segment BEGIN ==== ###
            # ① Collect all 4-tuples: from the question itself + planner response
            mb_segments = []
            tuple_list = find_tuples(question)
            print("tuple_list:", tuple_list)

            if tuple_list:
                mb = get_mb(video_path, args.json_folder)
                dump['agents'].append('memorybank')

                for alias_c, f_n, x, y in tuple_list:
                    # 1) Use time + space to locate the real gid
                    t_sec = f_n * duration
                    gid = mb.find_by_time_location(t_sec, x, y)
                    # print("gid:", gid)
                    # 2) If not found, skip; if found, can save alias→gid
                    if gid is None:
                        continue
                    if alias_c:                          # c6, c15, etc. in the question
                        mb.alias_of[int(alias_c)] = gid  # Just record, i.e., c6, c15 in the question correspond to gid

                    traj = mb.get_trajectory(gid) # Contains all trajectories for this id, including x, y values and corresponding time for each frame
                    # print(traj)
                    if not traj:
                        continue
                    seg = [traj['trajectory'][0]['time'],
                        traj['trajectory'][-1]['time']] # Get the start and end time of the trajectory
                    mb_segments.append({
                        "gid": gid, # id in the trajectory
                        "alias": alias_c,
                        "segment": seg, # time segment when this id appears
                        "category": traj['category'], # category of this id
                        "trajectory": traj["trajectory"]
                    })

                dump['memorybank_results'] = mb_segments
            # ---------- INSERT END ---------------------------------------
            MIN_LEN = getattr(DATASETS.get(args.dataset), 'MIN_LEN', 16)  # The minimum duration for Answerer as defined by the dataset
            if mb_segments:                                               # At least 1 target matched
                # ① Take the union of all target appearance intervals (earliest start & latest end)
                seg_start = min(seg['segment'][0] for seg in mb_segments)
                seg_end   = max(seg['segment'][1] for seg in mb_segments)
                print("seg_start,seg_end:", seg_start, seg_end)

                # ② Ensure segment length ≥ MIN_LEN (if too short, symmetrically expand both ends)
                if seg_end - seg_start < MIN_LEN:
                    pad = (MIN_LEN - (seg_end - seg_start)) / 2
                    seg_start = max(0, seg_start - pad)
                    seg_end   = min(duration, seg_end + pad)

                # ③ Write pred / conf, skip Grounder
                pred = [[seg_start, seg_end]]
                conf = [1.0]
                do_grounding = False
                dump['pred'] = pred # after expansion
                dump['conf'] = conf

            if adapter_state['planner'] and (args.auto_rephrasing or args.auto_planning):
                print('=============== planner ===============')

                dump['agents'].append('planner')
                # -------------------------------------------------
                # 1. First generate MemoryBank description string
                # -------------------------------------------------
                is_first_last = is_first_last_query(question)
                mb_note = ""
                if mb_segments and not is_first_last:           # ★ Only add for normal tuple prompts
                    seg_str = ", ".join(
                        f"{s['alias'] or s['gid']}:[{s['segment'][0]:.1f}s–{s['segment'][1]:.1f}s]"
                        for s in mb_segments
                    )
                    mb_note = (
                        "\n\n[MemoryBank Context]\n"
                        f"Detected tuple(s): {tuple_list}\n"
                        f"Segment union  : {pred[0]}\n" # The minimal video length where all object ids appear
                        f"Per-object seg : {seg_str}\n" # Segment length for each object id
                        "=> Grounder & Verifier can be skipped."
                    )

                # -------------------------------------------------
                # 2. Concatenate the final text to send to Planner
                # -------------------------------------------------
                # planner_text = PLANNER_PROMPT.format(question) + mb_note
                planner_text = PLANNER_PROMPT
                USER_PROMPT = f"[QUESTION]\n{question}\n[END]"
                messages = [
                {
                    "role": "system",
                    "content": "You are a helpful assistant.\n" + planner_text   # ★ Insert
                },
                {
                    'role':
                    'user',
                    'content': [{
                        'type': 'video',
                        'video': video_path,
                        'num_threads': args.num_threads,
                        'min_pixels': 36 * 28 * 28,
                        'max_pixels': 64 * 28 * 28,
                        'max_frames': 30,
                        'fps': 1.0
                    }, {
                        'type': 'text',
                        'text': USER_PROMPT
                    }]
                }]

                text = processor.apply_chat_template(messages, add_generation_prompt=True) # This line merges the previously constructed multi-turn messages (messages)—including system-level instructions and user messages with video+question—into the raw text (text) that the model actually receives. processor.apply_chat_template() is a function from Hugging Face's Transformers library for converting multi-turn messages into model input.
                print(text)
                images, videos = process_vision_info(messages)
                data = processor(text=[text], images=images, videos=videos, return_tensors='pt')
                data = data.to(device)

                model.base_model.disable_adapter_layers() # In short, these two lines are for flexibly switching different role adapters on a large model and ensuring that only the required adapter layers participate in inference.
                model.base_model.enable_adapter_layers()
                model.set_adapter('planner') # Set model to planner role

                output_ids = model.generate(
                    **data,
                    do_sample=True,  # 1. Do not enable random sampling; set to True to use temperature/Top-k/Top-p sampling
                    temperature=0.7, # Set to None means no temperature parameter, i.e., no randomness in sampling
                    top_p=0.9,
                    top_k=None,
                    repetition_penalty=None, # 5. Repetition penalty, >1 makes the model repeat less; None disables
                    max_new_tokens=256)

                assert data.input_ids.size(0) == output_ids.size(0) == 1
                output_ids = output_ids[0, data.input_ids.size(1):]
                if output_ids[-1] == processor.tokenizer.eos_token_id:
                    output_ids = output_ids[:-1] # remove EOS token
                response = processor.decode(output_ids, clean_up_tokenization_spaces=False) # Finally use processor.decode (equivalent to tokenizer's decode) to convert the token ID list into a readable text string. clean_up_tokenization_spaces=False keeps the original space layout, no extra processing
                print(response)

                dump['planner_response'] = response

                use_grounder = use_verifier = use_answerer = False
                action = {"type":"grounder"}   # Unified default main action, to avoid NameError
                planner_use_crops = False
                # planner_crop_targets = None # ["(c5,0.32,...)"]
                has_loc_tool = False          # Record whether there is already a localizer tool_call

                raw_resp = response.strip()

                try:
                    # -------- Robust JSON extraction --------
                    m = re.search(r'(\{.*\}|\[.*\])', raw_resp, re.S)   # Capture the first {...} or [...]
                    if not m:
                        raise ValueError("No JSON object found in planner response")
                    plan_str = m.group(1)
                    # ----------------------------------------
                    acts = json.loads(plan_str)
                    if not isinstance(acts, list):
                        acts = [acts]

                    for ac in acts:
                        t = ac.get('type', '').lower()
                        if t == 'grounder':
                            use_grounder = True
                            use_answerer = True

                        elif t == 'verifier':
                            use_verifier = True

                        elif t == 'answerer':
                            use_answerer = True

                        elif t == 'tool_call' and ac.get('tool', '').lower() == 'object_crop':
                            planner_use_crops = True

                        elif t == 'tool_call' and ac.get('tool', '').lower() == 'localizer':
                            has_loc_tool = True
                            action = ac                # Use as main action
                            use_grounder = use_verifier = use_answerer = False
                            break                      # Stop: ignore subsequent actions

                except Exception as e:
                    print('WARNING: Failed to parse planner response JSON:', e)

                if (is_object_level_question(question) or is_object_description_question(question)) and not planner_use_crops:
                    print("Auto‑enable object_crop (Planner omitted it for object‑level QA).")
                    planner_use_crops = True
                    use_answerer = True            # Answerer is definitely needed
                # If the question type is first/last, but Planner did not provide a localizer tool → auto-replace
                if is_first_last and not has_loc_tool:
                    print("Auto‑insert localizer (Planner omitted it for a first/last query).")
                    action = {"type":"tool_call","tool":"localizer"}
                    use_grounder = use_verifier = use_answerer = False               
                if not use_grounder:
                    do_grounding = False
                if not use_answerer:
                    do_answering = False

            if (action['type'].lower() == 'tool_call') and (action["tool"].lower() == 'localizer'):

                tpl_list = extract_tuples(question)

                if not tpl_list:
                    print("Planner chose localizer but provided no 4‑tuple — fallback to grounder.")
                    # --- fallback plan ---
                    do_grounding = True
                    do_answering = True
                    # Reset action to grounder (optional)
                    action = {"type":"grounder"}
                    # Do not execute the following locate_first_last branch
                else:
                    tpl = tpl_list[0]
                    result = locate_first_last(video_path, tpl, duration,
                                            args.json_folder)

                    dump['agents'].append('localizer')

                    if result is not None:
                        dump['answer']   = str(result)      # The answer read for evaluation
                        dump['response'] = dump['answer']   # Keep field consistent
                    else:
                        dump['answer']   = '[]'             # Fallback
                        dump['response'] = 'Could not localize.'
                    # ==== Debug output ====
                    print(f"[Localizer] results: {dump['response']}")
                    dumps.append(dump)
                    continue        # ★ Skip the following grounder / verifier / answerer
                
            if do_grounding:
                print('=============== grounder ===============')

                dump['agents'].append('grounder')

                query = parse_query(query)

                messages = [
                {
                    "role": "system",
                    "content": "You are a helpful assistant.\n" + TUPLE_GUIDE   # ★ Insert
                },
                {
                    'role':
                    'user',
                    'content': [{
                        'type': 'video',
                        'video': video_path,
                        'num_threads': args.num_threads,
                        'min_pixels': 36 * 28 * 28,
                        'max_pixels': 64 * 28 * 28,
                        'max_frames': 30,
                        'fps': 1.0
                    }, {
                        'type': 'text',
                        'text': GROUNDER_PROMPT.format(query)
                    }]
                }]

                text = processor.apply_chat_template(messages, add_generation_prompt=True)
                print(text)
                images, videos = process_vision_info(messages) # Process video information
                data = processor(text=[text], images=images, videos=videos, return_tensors='pt') # Convert text, image, and video data to tensors
                data = data.to(device) 

                model.base_model.disable_adapter_layers()
                model.base_model.enable_adapter_layers()
                model.set_adapter('grounder')

                output_ids = model.generate(
                    **data,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    repetition_penalty=None,
                    max_new_tokens=256)

                assert data.input_ids.size(0) == output_ids.size(0) == 1
                output_ids = output_ids[0, data.input_ids.size(1):]
                if output_ids[-1] == processor.tokenizer.eos_token_id:
                    output_ids = output_ids[:-1]
                response = processor.decode(output_ids, clean_up_tokenization_spaces=False)
                print(response)

                dump['grounder_response'] = response
                dump['grounder_success'] = len(model.reg) > 0

                if dump['grounder_success']:
                    # 1. extract timestamps and confidences
                    blob = model.reg[0].cpu().float()
                    pred, conf = blob[:, :2] * duration, blob[:, -1].tolist()

                    # 2. clamp timestamps, prevent output times from exceeding duration
                    pred = pred.clamp(min=0, max=duration)

                    # 3. round timestamps to units
                    unit = getattr(DATASETS.get(args.dataset), 'UNIT', 0.001)
                    pred = torch.round(pred / unit).long() * unit

                    # 4. sort timestamps, in case the model gives a segment with end < start, roll(1) swaps the two elements
                    inds = (pred[:, 1] - pred[:, 0] < 0).nonzero()[:, 0]
                    pred[inds] = pred[inds].roll(1)

                    # 5. convert timestamps to list
                    pred = pred.tolist()
                else:
                    print('WARNING: Failed to parse grounder response')

                    if adapter_state['verifier']:
                        pred = [[i * duration / 6, (i + 2) * duration / 6] for i in range(5)]
                        conf = [0] * 5
                    else:
                        pred = [[0, duration]]
                        conf = [0]

                print(pred[0], span, duration)
                dump['pred'] = pred
                dump['conf'] = conf

            if do_grounding and adapter_state['verifier'] and len(pred) > 1:
                print('=============== verifier ===============')

                dump['agents'].append('verifier')

                # using top-5 predictions
                probs = []
                for cand in pred[:5]:
                    s0, e0 = parse_span(cand, duration, 2) #parse_span([s0, e0], duration, 2): clamp s0, e0 to [0, duration]; ensure (e0 – s0) >= 2 seconds, if not, expand both ends equally.
                    offset = (e0 - s0) / 2
                    s1, e1 = parse_span([s0 - offset, e0 + offset], duration) # New [s1, e1] = [s0 − offset, e0 + offset] expands the original segment forward and backward by half its window, ensuring a looser inclusion of the original segment; also clamped to valid range by parse_span.

                    # percentage of s0, e0 within s1, e1
                    s = (s0 - s1) / (e1 - s1)
                    e = (e0 - s1) / (e1 - s1)

                    messages = [{
                        'role':
                        'user',
                        'content': [{
                            'type': 'video',
                            'video': video_path,
                            'num_threads': args.num_threads,
                            'video_start': s1,
                            'video_end': e1,
                            'min_pixels': 36 * 28 * 28,
                            'max_pixels': 64 * 28 * 28,
                            'max_frames': 16,
                            'fps': 2.0
                        }, {
                            'type': 'text',
                            'text': VERIFIER_PROMPT.format(question)
                        }]
                    }]

                    text = processor.apply_chat_template(messages, add_generation_prompt=True)
                    print(text)
                    images, videos = process_vision_info(messages) # If the input is image not video, so there is an images parameter. process_vision_info will load frames within the specified time interval (according to your fps, max_frames, etc.).
                    data = processor(text=[text], images=images, videos=videos, return_tensors='pt')

                    # ===== insert segment start/end tokens =====
                    video_grid_thw = data['video_grid_thw'][0] # data['video_grid_thw'] is a tuple [T,H,W] T = total frames; H×W = number of "grids" per frame feature map (divided by 4 because each patch corresponds to four pixel blocks? Depends on model preprocessing implementation)
                    num_frames, window = int(video_grid_thw[0]), int(video_grid_thw[1] * video_grid_thw[2] / 4)
                    assert num_frames * window * 4 == data['pixel_values_videos'].size(0) # pixel_values_videos flattens all frame visual features into a long vector, its length should be exactly num_frames * window * 4. This assert checks the match to ensure no out-of-bounds indexing later.

                    pos_s, pos_e = round(s * num_frames), round(e * num_frames)
                    pos_s, pos_e = min(max(0, pos_s), num_frames), min(max(0, pos_e), num_frames)
                    assert pos_s <= pos_e, (num_frames, s, e)

                    base_idx = torch.nonzero(data['input_ids'][0] == model.config.vision_start_token_id).item()
                    pos_s, pos_e = pos_s * window + base_idx + 1, pos_e * window + base_idx + 2

                    input_ids = data['input_ids'][0].tolist()
                    input_ids.insert(pos_s, model.config.seg_s_token_id)
                    input_ids.insert(pos_e, model.config.seg_e_token_id)
                    data['input_ids'] = torch.LongTensor([input_ids])
                    data['attention_mask'] = torch.ones_like(data['input_ids'])
                    # ===========================================

                    data = data.to(device)

                    model.base_model.disable_adapter_layers()
                    model.base_model.enable_adapter_layers()
                    model.set_adapter('verifier')

                    with torch.inference_mode():
                        logits = model(**data).logits[0, -1].softmax(dim=-1) # model(**data) generates a new logits sequence after the inserted marker, takes the last position ([0, -1]) logits and does softmax to get a probability distribution over the vocabulary tokens.

                    # NOTE: magic numbers here
                    # In Qwen2-VL vocab: 9454 -> Yes, 2753 -> No
                    score = (logits[9454] - logits[2753]).sigmoid().item() # Use the softmax probability difference P(Yes) - P(No), then pass through a sigmoid to get a score between (0,1): closer to 1 means the model is more inclined to "Yes, this segment can answer the question"; closer to 0 means more inclined to "No, it can't".
                    probs.append(score)

                ranks = torch.Tensor(probs).argsort(descending=True).tolist() # Sort all scores from high to low
                print(probs)
                print(ranks)

                pred = [pred[idx] for idx in ranks]
                conf = [conf[idx] for idx in ranks]
                print(pred[0], span, duration) # Output the highest scoring, i.e., most confident segment

                dump['probs'] = probs
                dump['ranks'] = ranks
                dump['pred_ori'] = dump['pred'] # Backup of prediction produced by grounder
                dump['conf_ori'] = dump['conf']
                dump['pred'] = pred
                dump['conf'] = conf

            if do_answering:
                print('=============== answerer ===============')

                dump['agents'].append('answerer')

                # choose the potential best moment, the most likely predicted video segment
                selected = pred[0] if 'pred' in dump else [0, duration] # As long as a 4-tuple appears, grounding will be skipped, so don't worry about grounding's pred overwriting the 4-tuple track's pred; here pred is the minimal video segment length where all object ids appear and is expanded to be greater than 16s

                min_len = getattr(DATASETS.get(args.dataset), 'MIN_LEN', 16)
                s, e = parse_span(selected, duration, min_len) # minimum length 16s
                print([s, e], span, duration)
                used_video_path = video_path
                out_dir = "/workspace/VideoMind/outputs_2b/tum_traffic_annotatedvideos"
                extra_note = ""
                # print("MB segments =", len(mb_segments))
                # print(mb_segments)
                if mb_segments:
                    used_video_path, extra_note = annotate_video_segment(
                        video_path, [s, e], mb_segments, fps_target=2.0, out_dir=out_dir, prefix="demo"
                    )

                # -------- decide & extract object crops --------
                tuple_dict = {}                      # alias -> [ (f_n,x,y) , ... ]
                # ① Directly use the 4-tuple in the question
                for alias, f_n, x, y in extract_tuples(question):
                    if alias:          # Only keep tuples with c??
                        tuple_dict.setdefault(int(alias), []).append((f_n, x, y))

                # ② If the question does not have it, but Planner requires crops → fallback to response (not needed, do not refer to planner's response as it's messy)
                # if not tuple_dict and args.enable_object_crops and planner_use_crops:
                #     for alias, f_n, x, y in extract_tuples(response):
                #         if alias:
                #             tuple_dict.setdefault(int(alias), []).append((f_n, x, y))

                # ③ Decide which MB trajectories to crop based on tuple_dict
                sel_mb_segments = mb_segments
                if tuple_dict:
                    sel_mb_segments = [seg for seg in mb_segments
                                    if seg.get('alias') and int(seg['alias']) in tuple_dict]

                crops_info = []
                if args.enable_object_crops and sel_mb_segments and planner_use_crops:
                    crop_dir = nncore.join(
                        '/workspace/VideoMind/outputs_2b/outputs_crops',
                        nncore.base_name(video_path).rsplit('.', 1)[0]
                    )
                    print("== Will crop? ==",
                        args.enable_object_crops,
                        planner_use_crops,
                        len(sel_mb_segments))
                    crops_info = extract_object_crops(
                        video_path=video_path,
                        mb_segments=sel_mb_segments,
                        out_dir=crop_dir,
                        prefix=f'{i}',
                        tuple_targets=tuple_dict or None  # None → select 1 frame by area
                    )
                    dump['object_crops'] = crops_info

                # ② Compose prompt
                prompt_with_note = extra_note + prompt
                if used_video_path != video_path:      # Indicates cropping was done
                    new_s = 0
                    new_e = e - s        # Original segment length
                else:                                  # Original video
                    new_s, new_e = s, e
                messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a helpful assistant.\n"
                        "When close‑up images are provided, and the question asks about an "
                        "object’s category, whether two objects belong to the same category, "
                        "or a description of key details of the object, you MUST prioritise the image(s); "
                        "use the accompanying video only as auxiliary context.\n"
                        "The attached image crops have been extracted **exactly for the object(s) "
                        "referenced by the 4‑tuple(s) in the question**; they show the target in the clearest view available.\n"
                        + TUPLE_GUIDE + "\n" + ("\n" + FORMAT_GUIDE if is_object_description_question(question) else "")
                    )
                },    
                {
                    'role':
                    'user',
                    'content': [{
                        'type': 'video',
                        'video': used_video_path,
                        'num_threads': args.num_threads,
                        'video_start': new_s,
                        'video_end': new_e,
                        'min_pixels': 64 * 28 * 28,
                        'max_pixels': 128 * 28 * 28,
                        'max_frames': 32,
                        'fps': 2.0 # The model reads at 2 frames per second into the VLM
                    }, {
                        'type': 'text',
                        'text': prompt_with_note
                    }] + ([{"type":"image","image":ci["path"]} for ci in crops_info[:4]]
                    if crops_info else [])
                }]

                text = processor.apply_chat_template(messages, add_generation_prompt=True)
                if is_mcq and args.style == 'mcq':
                    text += 'Best Option: ('
                print(text)
                images, videos = process_vision_info(messages)
                data = processor(text=[text], images=images, videos=videos, return_tensors='pt')
                data = data.to(device)

                if adapter_state['answerer']:
                    model.base_model.disable_adapter_layers()
                    model.base_model.enable_adapter_layers()
                    model.set_adapter('answerer')
                    context = nullcontext
                else:
                    context = model.disable_adapter

                with context(): # If there is no answerer weight, run model.disable_adapter to turn off all adapter weights
                    output_ids = model.generate(
                        **data,
                        do_sample=False,
                        temperature=None,
                        top_p=None,
                        top_k=None,
                        repetition_penalty=None,
                        max_new_tokens=256)

                assert data.input_ids.size(0) == output_ids.size(0) == 1
                output_ids = output_ids[0, data.input_ids.size(1):]
                if output_ids[-1] == processor.tokenizer.eos_token_id:
                    output_ids = output_ids[:-1]
                response = processor.decode(output_ids, clean_up_tokenization_spaces=False)
                print(response)
                # 1. Move the correct answer from annos to a new name for debugging without interfering with evaluation
                if 'answer' in dump:                       # dump['answer'] ← GT
                    dump['gt_answer'] = dump.pop('answer') # Store in gt_answer, or any name
                                                        # Now dump no longer has 'answer'
                response_text = response.strip()

                if is_mcq:                              # ① Multiple choice
                    import re
                    m = re.search(r'([ABCD])', response_text, re.I)
                    clean_ans = m.group(1).upper() if m else ''

                elif ('yes' in response_text.lower()[:5] or      # ② If it's a binary question, answer is yes/no.
                    'no' in response_text.lower()[:5]):
                    txt = response_text.lower()
                    clean_ans = 'Yes' if 'yes' in txt[:5] else 'No'

                else:                                   # ③ Other open-ended → output as is
                    clean_ans = response_text
                dump['answer'] = clean_ans # answer and id are only needed for evaluation

                # 4. Other debug info as usual
                dump['answerer_response'] = response
                dump['response']          = response
            dumps.append(dump)
            # ===== Unified memory release to prevent slow memory increase =====
            del data, output_ids         # ← Manually delete the largest memory-consuming variables in this round
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()     # Optional, but recommended
    nncore.dump(dumps, pred_path)
