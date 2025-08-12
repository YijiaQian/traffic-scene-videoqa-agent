# run_agent_eval.py
import argparse, os, json
from videomind.dataset.hybrid import DATASETS
from video_qa_agent import VideoQAAgent

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--split',   default='test')
    ap.add_argument('--output_dir', required=True)
    ap.add_argument('--base_model', required=True)
    ap.add_argument('--grounder_adapter', required=True)
    ap.add_argument('--verifier_adapter', required=True)
    ap.add_argument('--chunk', type=int, default=1)
    ap.add_argument('--index', type=int, default=0)
    ap.add_argument('--max_videos', type=int, default=10,
                    help='Upper limit on unique videos to load (0 = no limit)')
    ap.add_argument('--json_folder', default="/workspace/VideoMind/memorybank")
    return ap.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    base_agent = VideoQAAgent(
        video_path      = None,                 
        json_folder     = args.json_folder,
        base_model_path = args.base_model,
        grounder_adapter= args.grounder_adapter,
        verifier_adapter= args.verifier_adapter,
        device          = "cuda",
        num_threads     = 1
    )
    annos_all = DATASETS.get(args.dataset).load_annos(split=args.split)
    if args.max_videos > 0:
        seen, filtered = set(), []
        for a in annos_all:
            vid = a['video_path']
            if vid not in seen:
                if len(seen) == args.max_videos:
                    break
                seen.add(vid)
            filtered.append(a)
        annos_all = filtered
        print(f"[Info] Kept {len(seen)} unique videos, {len(annos_all)} QA samples")
    annos = [annos_all[i::args.chunk] for i in range(args.chunk)][args.index]

    dumps = []  
    for item in annos:
        video = item['video_path']
        question = item['question_raw']
        gt = item['answer_raw']
        agent = base_agent.fork_for_video(
            video_path  = video,
            json_folder = args.json_folder
        )

        plan, answer = agent.answer_question(question)
        dumps.append({
            "id": item['id'],
            "video_path": video,
            "question": question,
            "plan": plan,
            "ground truth": gt,
            "answer": answer
        })
        print(f"id: [{item['id']}], question: {question}, plan: {plan}, gt:{gt}, answer: {answer}")

    out_path = os.path.join(args.output_dir, f"chunk_{args.index}.json")
    with open(out_path, 'w') as f:
        json.dump(dumps, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
