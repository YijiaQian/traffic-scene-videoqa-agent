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
# video2mb = {}                          # 缓存

# ---------- 正则：抽 (c??, f_n, x, y) ----------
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

# ---------- 对象描述（caption）专用关键词 ----------
DESC_PATTERNS = (
    # 你给出的五个典型模板核心词
    "main features of",          # What are the main features of …
    "key details of",            # key details of …
    "main visual characteristics of",
    "main characteristics of",
    "distinguishing features of",

    # 可选补充的通用词，提高召回
    "describe its appearance",
    "visual description of",
)

def is_object_level_question(q: str) -> bool:
    ql = q.lower()
    return any(p in ql for p in OBJ_LEVEL_PATTERNS) and bool(find_tuples(q))

def is_object_description_question(q: str) -> bool:
    """
    判断是否为“对象描述 / caption”题：
      1) 问题里出现至少一个 4‑tuple；且
      2) 句子包含 DESC_PATTERNS 中的词汇
    """
    ql = q.lower()
    has_tuple = bool(find_tuples(q))
    has_desc  = any(p in ql for p in DESC_PATTERNS)
    return has_tuple and has_desc
    
def is_first_last_query(q: str) -> bool:
    """
    判断问题是否在问“首帧 / 末帧的标准化时空定位”。
    满足 4 个关键词即可：
        first & last & frame 以及 (spatiotemporal | location | localization | position)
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
        c, f_n, x, y = m.groups() # 提取 c, f_n, x, y，这里的c是指用正则表达式匹配后的c后面的数字
        tuples.append((c, float(f_n), float(x), float(y)))
    return tuples

def extract_tuples(src_text: str | None) -> list[tuple[str | None, float, float, float]]:
    """
    从任意文字里用正则抽取 (c, f_n, x, y) 4‑tuple 列表。
    与 find_tuples 功能一致，但容错更多；后续只用这一个接口。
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
    parser.add_argument('--max_videos', type=int, default=0, # 0 = 不限制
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
    adapter_state = dict(planner=False, verifier=False, answerer=False) # 初始化adapter_state字典，planner、verifier、answerer都预先设为False

    print('Initializing role *grounder*')
    model, processor = build_model(args.model_gnd_path, device=args.device)
    model = model.to(dtype=torch.float16)
    device = next(model.parameters()).device # 获取模型参数所在的设备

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

    annos = DATASETS.get(args.dataset).load_annos(split=args.split) # annos 是列表包含了所有样本的标注信息，包括视频路径、问题、选项、答案等
    annos = [annos[i::args.chunk] for i in range(args.chunk)][args.index]
    if args.max_videos > 0:
        seen, filtered = set(), []
    for a in annos:
        item_id = a['id']
        vid = a['video_path']
        if vid not in seen:
            if len(seen) == args.max_videos:
                break                    # 已够 N 个视频 → 退出循环
            seen.add(vid)
        filtered.append(a)
    annos = filtered
    print(f'>> Keeping {len(seen)} videos, {len(annos)} QA samples')

    dumps = []
    with torch.inference_mode():
        for i in nncore.ProgressBar(range(len(annos))):
            anno = copy.deepcopy(annos[i])
            dump = copy.deepcopy(annos[i]) # dump 是字典包含了当前样本的预测结果，包括代理、预测时间戳、置信度、预测片段等，

            video_path, duration, span = anno['video_path'], anno.get('duration'), anno.get('span')

            if duration is None:
                duration = get_duration(video_path, num_threads=args.num_threads) # 获取视频时长，这里的num_threads是线程数，默认是1,可以根据多核cpu的线程数来设置
                dump['duration'] = duration
                print(f"\nThe length of the video is {duration}s")

            print()
            print(video_path)
            print(duration)

            # sometimes the sample is for grounding only
            #do_answering = all(k in anno for k in ('question', 'options'))
            # AFTER
            do_answering = 'question' in anno
            is_mcq = 'options' in anno          # 如果有选项存在那就是True，后面构造 prompt 时用
            if do_answering:
                question, options, ans = anno['question'], anno.get('options'), anno.get('ans') # 获取问题、选项、答案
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
                    )  #后面加上的，也就是让模型先回答Yes or No，然后解释原因,这个原因是不会被记分的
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
            ### ==== MemoryBank 检索段 BEGIN ==== ###
            # ① 收集所有四元组：问题本身 + planner 回复
            mb_segments = []
            tuple_list = find_tuples(question)
            print("tuple_list:", tuple_list)

            if tuple_list:
                mb = get_mb(video_path, args.json_folder)
                dump['agents'].append('memorybank')

                for alias_c, f_n, x, y in tuple_list:
                    # 1) 先用时间 + 空间定位真实 gid
                    t_sec = f_n * duration
                    gid = mb.find_by_time_location(t_sec, x, y)
                    # print("gid:", gid)
                    # 2) 如果找不到，跳过；找到后可保存 alias→gid
                    if gid is None:
                        continue
                    if alias_c:                          # 题面里的 c6、c15 等
                        mb.alias_of[int(alias_c)] = gid  # 仅做记录,就是题目中的c6、c15对应的gid

                    traj = mb.get_trajectory(gid) #包含了这个id所包含的所有轨迹，包括每一帧的x,y值和对应的时间
                    # print(traj)
                    if not traj:
                        continue
                    seg = [traj['trajectory'][0]['time'],
                        traj['trajectory'][-1]['time']] # 获取轨迹的开始和结束时间
                    mb_segments.append({
                        "gid": gid, #是轨迹中的id
                        "alias": alias_c,
                        "segment": seg, #这个id出现的时间段
                        "category": traj['category'], #这个id的类别
                        "trajectory": traj["trajectory"]
                    })

                dump['memorybank_results'] = mb_segments
                # print("memorybank_results:", mb_segments)

                # if mb_segments: #取一个所有和问题相关的物体的轨迹中最长的那一条，实际上这个代码应该保留下来所有和物体相关的轨迹
                #     sel = max(mb_segments, key=lambda s: s['segment'][1]-s['segment'][0])
                #     pred = [sel['segment']]
                #     conf = [1.0]
                #     do_grounding = False
                #     print(f"[MemoryBank] use segment {pred[0]} via gid {sel['gid']} (alias {sel['alias']})")
            ### ==== MemoryBank 检索段 END ==== ###
            # ---------- INSERT END ---------------------------------------
            MIN_LEN = getattr(DATASETS.get(args.dataset), 'MIN_LEN', 16)  # 数据集定义的 Answerer 最小时长
            if mb_segments:                                               # 至少命中了 1 个目标
                # ① 取所有目标出现区间的并集（最早开始 & 最晚结束）
                seg_start = min(seg['segment'][0] for seg in mb_segments)
                seg_end   = max(seg['segment'][1] for seg in mb_segments)
                print("seg_start,seg_end:", seg_start, seg_end)

                # ② 保证片段长度 ≥ MIN_LEN（太短就向两端对称扩充）
                if seg_end - seg_start < MIN_LEN:
                    pad = (MIN_LEN - (seg_end - seg_start)) / 2
                    seg_start = max(0, seg_start - pad)
                    seg_end   = min(duration, seg_end + pad)

                # ③ 写入 pred / conf，跳过 Grounder
                pred = [[seg_start, seg_end]]
                conf = [1.0]
                do_grounding = False
                dump['pred'] = pred #经过扩充后的
                dump['conf'] = conf

            if adapter_state['planner'] and (args.auto_rephrasing or args.auto_planning):
                print('=============== planner ===============')

                dump['agents'].append('planner')
                # -------------------------------------------------
                # 1. 先生成 MemoryBank 描述串
                # -------------------------------------------------
                is_first_last = is_first_last_query(question)
                mb_note = ""
                if mb_segments and not is_first_last:           # ★ 只在普通 tuple 提示时加入
                    seg_str = ", ".join(
                        f"{s['alias'] or s['gid']}:[{s['segment'][0]:.1f}s–{s['segment'][1]:.1f}s]"
                        for s in mb_segments
                    )
                    mb_note = (
                        "\n\n[MemoryBank Context]\n"
                        f"Detected tuple(s): {tuple_list}\n"
                        f"Segment union  : {pred[0]}\n" #总的id对应的物体都出现的最小视频长度
                        f"Per-object seg : {seg_str}\n" #每个object id对应的片段长度
                        "=> Grounder & Verifier can be skipped."
                    )

                # -------------------------------------------------
                # 2. 拼接最终发给 Planner 的文字
                # -------------------------------------------------
                # planner_text = PLANNER_PROMPT.format(question) + mb_note
                planner_text = PLANNER_PROMPT
                USER_PROMPT = f"[QUESTION]\n{question}\n[END]"
                messages = [
                {
                    "role": "system",
                    "content": "You are a helpful assistant.\n" + planner_text   # ★ 插入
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

                text = processor.apply_chat_template(messages, add_generation_prompt=True) #这一行代码的作用是把之前构造好的多轮消息（messages）——包括 system 级别的说明和带有视频＋问题的 user 消息——合并成模型实际接收的那段原始文本（text）。processor.apply_chat_template() 是 Hugging Face 的 Transformers 库中用于将多轮消息转换为模型输入的函数。
                print(text)
                images, videos = process_vision_info(messages)
                data = processor(text=[text], images=images, videos=videos, return_tensors='pt')
                data = data.to(device)

                model.base_model.disable_adapter_layers() #总之，这两行是为了在一个大模型上灵活切换不同角色的 adapter，并确保推理时「只有需要的」adapter 层参与计算。
                model.base_model.enable_adapter_layers()
                model.set_adapter('planner') # 设置模型为 planner 角色

                output_ids = model.generate(
                    **data,
                    do_sample=True,  # 1. 不启用随机采样；改成 True 则用温度/Top-k/Top-p 采样
                    temperature=0.7, # 设置为 None 表示不使用温度参数，即不进行随机性采样
                    top_p=0.9,
                    top_k=None,
                    repetition_penalty=None, # 5. 重复惩罚，>1 会让模型更少复述同样的词；None 关闭
                    max_new_tokens=256)

                assert data.input_ids.size(0) == output_ids.size(0) == 1
                output_ids = output_ids[0, data.input_ids.size(1):]
                if output_ids[-1] == processor.tokenizer.eos_token_id:
                    output_ids = output_ids[:-1] #去掉 EOS 符号
                response = processor.decode(output_ids, clean_up_tokenization_spaces=False) #最后用 processor.decode（相当于 tokenizer 的 decode）把 token ID 列表转成一段可读的文本字符串。clean_up_tokenization_spaces=False 保留原始空格布局，不做额外处理
                print(response)

                dump['planner_response'] = response

                # try:
                #     parsed = json.loads(response)
                #     action = parsed[0] if isinstance(parsed, list) else parsed
                #     if args.auto_rephrasing and action['type'].lower() == 'grounder' and action['value']:
                #         query = action['value']
                #         dump['planner_parsed_query'] = query
                #     elif args.auto_planning and action['type'].lower() == 'answerer': #如果用户启用了自动规划，且 Planner 直接建议用 "answerer"（跳过 grounding），
                #         do_grounding = False
                # except Exception:
                #     print('WARNING: Failed to parse planner response')


                # action = {"type": "grounder"}
                # # 控制裁剪
                # planner_use_crops = False          # ← 是否启用 object_crop
                # planner_crop_targets = None        # ← 指定 tuple 列表，如 ["c5","c23"]

                # try:
                #     acts = json.loads(response) if response.strip().startswith('[') else [json.loads(response)]
                #     # 最后一个元素仍视为“主动作”，跟你原来逻辑保持一致
                #     action = acts[-1]

                #     for ac in acts:
                #         t = ac.get('type', '').lower()
                #         if is_first_last and t != 'localizer':
                #             # ⑧ 强兜底：题型判定为 first/last 但没选 localizer
                #             action = {"type":"localizer","value":question}
                #         # —— re‑phrasing：改 Grounder 查询 —— 
                #         elif args.auto_rephrasing and t == 'grounder' and ac.get('value'):
                #             query = ac['value']
                #             dump['planner_parsed_query'] = query

                #         # —— auto‑planning：直接跳过 Grounder —— 
                #         elif args.auto_planning and t == 'answerer':
                #             do_grounding = False
                #             if ac.get('use_crops', False):
                #                 planner_use_crops = True
                #                 planner_crop_targets = ac.get('targets')

                #         # —— tool_call: object_crop —— 
                #         elif t == 'tool_call' and ac.get('tool', '').lower() == 'object_crop':
                #             planner_use_crops = True
                #             planner_crop_targets = ac.get('targets')

                # except Exception:
                #     print('WARNING: Failed to parse planner response JSON')
                use_grounder = use_verifier = use_answerer = False
                action = {"type":"grounder"}   # 统一默认主动作，防掉 NameError
                planner_use_crops = False
                # planner_crop_targets = None # ["(c5,0.32,...)"]
                has_loc_tool = False          # 记录是否已有 localizer tool_call

                raw_resp = response.strip()

                try:
                    # -------- Robust JSON extraction --------
                    m = re.search(r'(\{.*\}|\[.*\])', raw_resp, re.S)   # 捕获首个 {...} 或 [...]
                    if not m:
                        raise ValueError("No JSON object found in planner response")
                    plan_str = m.group(1)
                    # ----------------------------------------
                    acts = json.loads(plan_str)
                    if not isinstance(acts, list):
                        acts = [acts]

                    for ac in acts:
                        t = ac.get('type', '').lower()

                        # 强兜底：如果是 first/last 问题却没选 localizer
                        # if is_first_last:
                        #     action =  {"type":"tool_call","tool":"localizer","value":ac.get("value")}
                        #     break

                        if t == 'grounder':
                            use_grounder = True
                            use_answerer = True
                            # if args.auto_rephrasing and ac.get('value'):
                            #     query = ac['value']
                            #     dump['planner_parsed_query'] = query

                        elif t == 'verifier':
                            use_verifier = True

                        elif t == 'answerer':
                            use_answerer = True
                            # if ac.get('use_crops', False):
                            #     planner_use_crops = True
                            #     planner_crop_targets = ac.get('value')

                        elif t == 'tool_call' and ac.get('tool', '').lower() == 'object_crop':
                            planner_use_crops = True
                            # targets = ac.get('value')
                            # planner_crop_targets = targets if isinstance(targets, list) else [targets]

                        elif t == 'tool_call' and ac.get('tool', '').lower() == 'localizer':
                            has_loc_tool = True
                            action = ac                # 作为主动作
                            use_grounder = use_verifier = use_answerer = False
                            break                      # 终止：后面动作忽略

                except Exception as e:
                    print('WARNING: Failed to parse planner response JSON:', e)

                if (is_object_level_question(question) or is_object_description_question(question)) and not planner_use_crops:
                    print("Auto‑enable object_crop (Planner omitted it for object‑level QA).")
                    planner_use_crops = True
                    use_answerer = True            # 一定需要 answerer
                # 如果题型是 first/last，但 Planner 没给 localizer 工具 → 自动替换
                if is_first_last and not has_loc_tool:
                    print("Auto‑insert localizer (Planner omitted it for a first/last query).")
                    action = {"type":"tool_call","tool":"localizer"}
                    use_grounder = use_verifier = use_answerer = False               
                if not use_grounder:
                    do_grounding = False
                if not use_answerer:
                    do_answering = False

            if (action['type'].lower() == 'tool_call') and (action["tool"].lower() == 'localizer'):
                # 1. 拿到题面里第一个四元组
                # tpl = find_tuples(action['value'])[0] or find_tuples(question)[0]  # 保证 len==1
                # 1) 把 value 里可能的 tuple 全部抓出来
                # val = action.get('value', '')
                # if isinstance(val, list):
                #     tpl_list = []
                #     for item in val:
                #         tpl_list += find_tuples(item)
                # else:                                   # str 或其他
                #     tpl_list = find_tuples(val)

                # # 2) 若仍为空，再从题面兜底
                # tpl_list = tpl_list or find_tuples(question)


                # 1) 先用正则在问题里找 tuple
                tpl_list = extract_tuples(question)

                if not tpl_list:
                    print("Planner chose localizer but provided no 4‑tuple — fallback to grounder.")
                    # --- fallback plan ---
                    do_grounding = True
                    do_answering = True
                    # 把 action 重置成 grounder     （可选）
                    action = {"type":"grounder"}
                    # 不再执行下面的 locate_first_last 分支
                else:
                    tpl = tpl_list[0]
                    result = locate_first_last(video_path, tpl, duration,
                                            args.json_folder)

                    dump['agents'].append('localizer')

                    if result is not None:
                        dump['answer']   = str(result)      # 评测读取的答案
                        dump['response'] = dump['answer']   # 保持字段一致
                    else:
                        dump['answer']   = '[]'             # 兜底
                        dump['response'] = 'Could not localize.'
                    # ==== 调试输出 ====
                    print(f"[Localizer] results: {dump['response']}")
                    dumps.append(dump)
                    continue        # ★ 跳过后面的 grounder / verifier / answerer
                
            if do_grounding:
                print('=============== grounder ===============')

                dump['agents'].append('grounder')

                query = parse_query(query)

                messages = [
                {
                    "role": "system",
                    "content": "You are a helpful assistant.\n" + TUPLE_GUIDE   # ★ 插入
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
                images, videos = process_vision_info(messages) # 处理视频信息
                data = processor(text=[text], images=images, videos=videos, return_tensors='pt') # 将文本、图像和视频数据转换为张量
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

                    # 2. clamp timestamps，防止输出的时间超出duration范围
                    pred = pred.clamp(min=0, max=duration)

                    # 3. round timestamps to units
                    unit = getattr(DATASETS.get(args.dataset), 'UNIT', 0.001)
                    pred = torch.round(pred / unit).long() * unit

                    # 4. sort timestamps，万一模型给出了一个 end < start 的段，就把那一行的 [s, e] 倒过来roll(1) 刚好把两个元素互换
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
                    s0, e0 = parse_span(cand, duration, 2) #parse_span([s0, e0], duration, 2) 会：把 s0, e0 限定在 [0, duration] 之间；确保 (e0 – s0) >= 2 秒，若不足则在两端各自等距扩展。
                    offset = (e0 - s0) / 2
                    s1, e1 = parse_span([s0 - offset, e0 + offset], duration) #新的 [s1, e1] = [s0 − offset, e0 + offset] 就是把原段向前、向后各扩展一半的窗口，确保更宽松地包含原片段；同样通过 parse_span 再限定于合法区间。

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
                    images, videos = process_vision_info(messages) #针对如果输入是image不是video的时候，所以有images这个参数。process_vision_info 会根据 video_start/video_end 去真实地载入那段时间区间内的帧（按你指定的 fps、max_frames 等参数抽帧）。
                    data = processor(text=[text], images=images, videos=videos, return_tensors='pt')

                    # ===== insert segment start/end tokens =====
                    video_grid_thw = data['video_grid_thw'][0] #data['video_grid_thw'] 是一个元组 [𝑇,𝐻,𝑊] T = 总帧数；H×W = 每帧特征图的“格子”数（被四除是因为每个 patch 对应四个像素块？具体取决于模型预处理实现）
                    num_frames, window = int(video_grid_thw[0]), int(video_grid_thw[1] * video_grid_thw[2] / 4)
                    assert num_frames * window * 4 == data['pixel_values_videos'].size(0) #pixel_values_videos 把所有帧的视觉特征按帧和窗口平铺存成了一长串向量，其长度应该正好等于 num_frames * window * 4。这个 assert 就是校验二者匹配，确保后续的 indexing 不会越界。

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
                        logits = model(**data).logits[0, -1].softmax(dim=-1) #model(**data) 会在刚插入的标记后生成新的 logits 序列，取最后一个位置（[0, -1]）的 logits 并做 softmax，得到一个对每个词汇表 token的概率分布。

                    # NOTE: magic numbers here
                    # In Qwen2-VL vocab: 9454 -> Yes, 2753 -> No
                    score = (logits[9454] - logits[2753]).sigmoid().item() #用 softmax 后的概率差 P(Yes) - P(No)，再过一个 sigmoid，得到一个 (0,1) 之间的分数：越接近 1 表示模型越倾向 “Yes，这段能回答问题”；越接近 0 则越倾向 “No，不行”。
                    probs.append(score)

                ranks = torch.Tensor(probs).argsort(descending=True).tolist() #将所有的得分从高到底排序
                print(probs)
                print(ranks)

                pred = [pred[idx] for idx in ranks]
                conf = [conf[idx] for idx in ranks]
                print(pred[0], span, duration) #输出得分最高的，也就是最自信的区间

                dump['probs'] = probs
                dump['ranks'] = ranks
                dump['pred_ori'] = dump['pred'] #grounder产出的prediction的备份
                dump['conf_ori'] = dump['conf']
                dump['pred'] = pred
                dump['conf'] = conf

            if do_answering:
                print('=============== answerer ===============')

                dump['agents'].append('answerer')

                # choose the potential best moment，最有可能的预测的视频片段
                selected = pred[0] if 'pred' in dump else [0, duration] #只要有四元组出现就会跳过grounding，所以不用担心grounding的pred会覆盖四元组track的pred，这里的pred是所有物体id都出现的且经过扩充大于16s的最小视频片段长度

                min_len = getattr(DATASETS.get(args.dataset), 'MIN_LEN', 16)
                s, e = parse_span(selected, duration, min_len) #最小长度16s
                print([s, e], span, duration)

                # if args.use_subtitle and 'subtitle_path' in anno and nncore.is_file(anno['subtitle_path']):
                #     subs = load_subtitle(anno['subtitle_path'])
                #     subs = [f'{round(a - s, 1)}s - {round(b - s, 1)}s, {t}\n' for a, b, t in subs if a >= s and b <= e]
                #     # use only the first 100 subtitles to save memory
                #     subs = ''.join(subs[:100])
                #     prompt = f'You are given a video with {round(e - s, 1)} seconds long.\nSubtitles:\n{subs}' + prompt
                # ① 若 mb_segments 非空 → 生成高亮视频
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
                # if args.enable_object_crops and planner_use_crops and mb_segments:
                #     # 1) 解析 Planner 给的 tuple 字符串
                #     if planner_crop_targets:
                #         for tup_str in planner_crop_targets:       # "(c5, 0.32, 0.41, 0.07)"
                #             m = TUPLE_PAT.search(tup_str)
                #             if not m:                 # 容错：Planner 格式错就跳过
                #                 continue
                #             alias, f_n, x, y = m.groups()
                #             if alias is None:         # 没写 c?? 就跳过
                #                 continue
                #             alias_id = int(alias)
                #             tuple_dict.setdefault(alias_id, []).append((float(f_n), float(x), float(y)))
                
                #     # 2) 若 Planner 没给 targets，但问题本身是 object-level → 全部 tuple
                #     elif is_object_level_question(question):
                #         for alias, f_n, x, y in tuple_list:
                #             if alias:
                #                 tuple_dict.setdefault(int(alias), []).append((f_n, x, y))
                
                #     # 3) 过滤 MemoryBank 片段，只留 Planner 指定 alias
                #     sel_mb_segments = mb_segments
                #     if tuple_dict:
                #         sel_mb_segments = [seg for seg in mb_segments
                #                         if seg.get('alias') and int(seg['alias']) in tuple_dict]
                
                #     crops_info = []
                #     if sel_mb_segments:
                #         crop_dir = nncore.join('/workspace/VideoMind/outputs_2b/outputs_crops',
                #                                 nncore.base_name(video_path).rsplit('.',1)[0])
                #         crops_info = extract_object_crops(
                #             video_path=video_path,
                #             mb_segments=sel_mb_segments,
                #             out_dir=crop_dir,
                #             prefix=f'{i}',
                #             tuple_targets=tuple_dict or None      # None 允许仅最大面积帧
                #         )
                #         dump['object_crops'] = crops_info
                # else:
                #     crops_info = []     
                
                # ① 直接用问题里的 4‑tuple
                for alias, f_n, x, y in extract_tuples(question):
                    if alias:          # 只保留写了 c?? 的元组
                        tuple_dict.setdefault(int(alias), []).append((f_n, x, y))

                # ② 如果问题没写，但 Planner 要求用 crops → 再从 response 里兜底,这一步不需要，不需要参考planner的response，因为很混乱
                # if not tuple_dict and args.enable_object_crops and planner_use_crops:
                #     for alias, f_n, x, y in extract_tuples(response):
                #         if alias:
                #             tuple_dict.setdefault(int(alias), []).append((f_n, x, y))

                # ③ 根据 tuple_dict 决定实际要裁剪的 MB 轨迹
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
                        tuple_targets=tuple_dict or None  # None → 按面积选 1 帧
                    )
                    dump['object_crops'] = crops_info

                # ② 拼 prompt
                prompt_with_note = extra_note + prompt
                if used_video_path != video_path:      # 说明做过裁剪
                    new_s = 0
                    new_e = e - s        # 原区间长
                else:                                  # 原视频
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
                        'fps': 2.0 #模型以每秒取2帧的读取速率输入到vlm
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

                with context(): #要是没有answer的权重，那运行model.disable_adapter，关闭所有adpater权重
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
                # 1. 把 annos 自带的正确答案挪个名，方便调试又不干扰评测
                if 'answer' in dump:                       # dump['answer'] ← GT
                    dump['gt_answer'] = dump.pop('answer') # 存到 gt_answer，或随意改名
                                                        # 现在 dump 里不再有 'answer'
                response_text = response.strip()

                if is_mcq:                              # ① 选择题
                    import re
                    m = re.search(r'([ABCD])', response_text, re.I)
                    clean_ans = m.group(1).upper() if m else ''

                elif ('yes' in response_text.lower()[:5] or      # ② 判断是二元题,那answer就为yes/no.
                    'no' in response_text.lower()[:5]):
                    txt = response_text.lower()
                    clean_ans = 'Yes' if 'yes' in txt[:5] else 'No'

                else:                                   # ③ 其它开放式 → 原样输出
                    clean_ans = response_text
                dump['answer'] = clean_ans #answer and id are only needed for evaluation

                # 4. 其他调试信息照旧
                dump['answerer_response'] = response
                dump['response']          = response
            dumps.append(dump)
            # ===== 统一释放显存，防止显存缓慢攀升 =====
            del data, output_ids         # ← 把本轮里占显存最大的变量手动删掉
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()     # 可选，但推荐
    nncore.dump(dumps, pred_path)
