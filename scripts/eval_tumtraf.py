import re
import argparse
import json
import numpy as np
# import torch.nn as nn
# import language_evaluation
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.cider.cider import Cider
# from pycocoevalcap.meteor.meteor import Meteor
# from pycocoevalcap.spice.spice import Spice
from multiprocessing import Pool
import ast
import sys
sys.path.append(".")
from openai import OpenAI
import random
from tabulate import tabulate  # Added for table formatting
import os

class GPTEvaluation:
    def __init__(self):
        self.client = OpenAI(api_key="you need to use your own openai key for evaluation on your local machine")

    def call_chatgpt(self, chatgpt_messages, max_tokens=40, model="gpt-3.5-turbo"):
        response = self.client.chat.completions.create(
            model=model, messages=chatgpt_messages, temperature=0.6, max_tokens=max_tokens
        )
        reply = response.choices[0].message.content
        total_tokens = response.usage.total_tokens
        return reply, total_tokens

    def prepare_chatgpt_message(self, prompt):
        system_message = "an evaluator who rates my answer based on the correct answer"
        messages = [{"role": "system", "content": system_message}]
        messages.append({"role": "user", "content": "{}".format(prompt)})
        
        return messages
    
    def forward(self, data):
        answer, GT = data
        prompts = "Rate my answer based on the correct answer out of 100, with higher scores indicating that the answer is closer to the correct answer, and you should be accurate to single digits like 62, 78, 41,etc. Output the number only"
        prompts = prompts + "This is the correct answer: " + GT + "This is my answer: " + answer
        
        output = ""
        messages = self.prepare_chatgpt_message(prompts)
        reply, total_tokens = self.call_chatgpt(messages, max_tokens=3000)

        output += reply
        output += "\n\n"

        output = output[:-2]

        return output

class TUMTraf_evaluation():
    def __init__(self, prediction_path, GT_path, qa_type_path):
        # self.language_eval = language_evaluation.CocoEvaluator(coco_types=["BLEU", "ROUGE_L", "CIDEr","METEOR", "SPICE"])
        self.chatgpt_eval = GPTEvaluation()
        self.prediction = self.load_jsonl(prediction_path)
        self.GT_qa = self.load_json(GT_path)
        #breakpoint()
        # GT_qa_ids = [item['sample_id'] for item in self.GT_qa]
        GT_qa_ids = [item['id'] for item in self.GT_qa]
        self.prediction = [item for item in self.prediction if item['id'] in GT_qa_ids]

        self.qa_type = self.load_json(qa_type_path)
        self.type_data = {}  # To store data per question type

        # Collect all question types from qa_type file
        self.all_question_types = set()
        # for key in self.qa_type:
        self.all_question_types.update(self.qa_type['scene_level'])
        self.all_question_types.update(self.qa_type['object_level'])

        # Initialize type_data for all question types
        self.type_data = {q_type: {"id": [], "answer": [], "GT": []} for q_type in self.all_question_types}

        self.GPT = False
        self.accuracy = {"id": [], "answer": [], "GT": []}
        self.match = {"id": [], "answer": [], "GT": []}
        self.language = {"id": [], "answer": [], "GT": []}
        self.spatial_temporal = {"id": [], "answer": [], "GT": []}
        self.merge_types = self.qa_type['class_merge']  # New: List of merged question types

    def evaluate_language_metrics(self, references, predictions):

        bleu_scorer = Bleu(4)  
        rouge_scorer = Rouge()
        cider_scorer = Cider()
        # meteor_scorer = Meteor()
        # spice_scorer = Spice()
        results = {}

        # BLEU
        bleu_scores, _ = bleu_scorer.compute_score(references, predictions)
        for i, score in enumerate(bleu_scores):
            results[f"BLEU-{i+1}"] = score

        # ROUGE_L
        rouge_score, _ = rouge_scorer.compute_score(references, predictions)
        results["ROUGE_L"] = rouge_score

        # CIDEr
        cider_score, _ = cider_scorer.compute_score(references, predictions)
        results["CIDEr"] = cider_score

        # METEOR
        # try:
        #     meteor_score, _ = meteor_scorer.compute_score(references, predictions)
        #     results["METEOR"] = meteor_score
        # except:
        #     results["METEOR"] = 0.0

        # # SPICE
        # try:
        #     spice_score, _ = spice_scorer.compute_score(references, predictions)
        #     results["SPICE"] = spice_score
        # except:
        #     results["SPICE"] = 0.0

        results["METEOR"] = 0.0
        results["SPICE"] = 0.0

        return results
        
    def merge_question_types(self):
        """
        Merge specified question types into combined groups and recalculate metrics.
        """
        # breakpoint()
        if not self.merge_types:
            return

        self.merged_data = {}
        for group_name, types_list in self.merge_types.items():
            merged_ids = []
            merged_answers = []
            merged_GTs = []
            for q_type in types_list:
                data = self.type_data.get(q_type, {"id": [], "answer": [], "GT": []})
                merged_ids.extend(data["id"])
                merged_answers.extend(data["answer"])
                merged_GTs.extend(data["GT"])
            self.merged_data[group_name] = {"id": merged_ids, "answer": merged_answers, "GT": merged_GTs}
            # Store in type_data to include in per-type evaluation
            self.type_data[group_name] = self.merged_data[group_name]

    def load_json(self, path):
        with open(path, 'r') as f:
            json_file = json.load(f)
        return json_file
    
    def load_jsonl(self, path):
        output = []
        with open(path, 'r') as f:
            for line in f:
                try:
                    result_data = json.loads(line)
                    if isinstance(result_data, list):        # ← 新增,如果output.json是列表格式先进行展开
                        output.extend(result_data)           # 展开进来
                    else:
                        output.append(result_data)
                except json.JSONDecodeError:
                    print(f"Warning: Line in {path} is not valid JSON.")
        return output


    # def eval_acc(self, data):
    #     scores = []
    #     for i in range(len(data["answer"])):
    #         answer = data["answer"][i]
    #         GT = data["GT"][i]
    #         if answer == GT:
    #             scores.append(1.0)
    #         else:
    #             scores.append(0.0)
    #     score = sum(scores) / len(scores) if scores else 0.0
    #     return score


    def parse_choice_response(self, response, all_choices):

        for char in [",", ".", "!", "?", ";", ":", "'"]:
            response = response.strip(char)

        candidates = []
        for choice in all_choices:
            if f"{choice}." in response or response.strip() == choice:
                candidates.append(choice)

        if len(candidates) == 0:
            # breakpoint()
            # print("error reponse:", response)
            pred_index = random.choice(all_choices)
        elif len(candidates) > 1:
            start_indexes = [response.rfind(f" {can} ") for can in candidates]
            pred_index = candidates[np.argmax(start_indexes)]
        else:
            pred_index = candidates[0]

        return pred_index


    def eval_acc(self, data):
        all_choices = ["A", "B", "C", "D"]
        scores = []
        for answer, GT in zip(data["answer"], data["GT"]):
            pred = self.parse_choice_response(answer, all_choices)  
            gt_choice = self.parse_choice_response(GT, all_choices)  

            if pred == gt_choice:
                scores.append(1.0)
            else:
                scores.append(0.0)

        score = sum(scores) / len(scores) if scores else 0.0
        return score

    def eval_chatGPT(self, data):
        with Pool(32) as p:  # Change the number based on your CPU cores
            scores = p.map(self.chatgpt_eval.forward, data)

        scores = list(map(float, scores))
        scores = sum(scores) / len(scores)
        return scores

    # def eval_language(self, data):
    #     answer = data["answer"]
    #     GT = data["GT"]
    #     if not answer or not GT:
    #         return {}
    #     results_gen = self.language_eval(answer, GT)
    #     return results_gen

    def eval_language(self, data):

        answers = {str(idx): [ans] for idx, ans in enumerate(data["answer"])}
        ground_truths = {str(idx): [gt] for idx, gt in enumerate(data["GT"])}

        if not answers or not ground_truths:
            return {}

        results_gen = self.evaluate_language_metrics(ground_truths, answers)
        return results_gen

    def eval_match(self, data):
        outs1 = []
        for i in range(len(data["answer"])):
            answer = data["answer"][i].strip().lower()
            GT = data["GT"][i].strip().lower()
            if ("yes" in GT and "yes" in answer) or ("no" in GT and "no" in answer):
                outs1.append(1.0)
            else:
                outs1.append(0.0)
        score = sum(outs1) / len(outs1) if outs1 else 0.0
        return score


    def temporal_distance(self, pred_time, gt_time):
        start_pred, end_pred = pred_time
        start_gt, end_gt = gt_time
        intersection = max(0, min(end_pred, end_gt) - max(start_pred, start_gt))
        union = max(end_pred, end_gt) - min(start_pred, start_gt)
        iou = intersection / (union + 1e-8) 
        return iou

    def spatial_distance(self, pred_center, gt_center):
        pred_x, pred_y = pred_center
        gt_x, gt_y = gt_center
        distance = np.sqrt((pred_x - gt_x) ** 2 + (pred_y - gt_y) ** 2)
        return distance

    def parse_tuples(self, entry):
        """
        Parse the coordinate tuple from a given entry string.
        This function returns a tuple of parsed coordinates or None if parsing fails.
        """
        try:
            coords = ast.literal_eval(re.sub(r'(c\d+)', r'"\1"', entry))
            return tuple(map(float, [coords[0][1], coords[0][2], coords[0][3]])), \
                tuple(map(float, [coords[1][1], coords[1][2], coords[1][3]]))
        except:
            # If parsing fails, try regex extraction
            matches = re.findall(r'[\[\(]?(?:c\d+,)?\s*([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*([\d.]+)[\]\)]?', entry)
            if len(matches) == 2:
                return tuple(map(float, [matches[0][1], matches[0][2], matches[0][3]])), \
                    tuple(map(float, [matches[1][1], matches[1][2], matches[1][3]]))
            else:
                return None
        
    def eval_spatiotemporal(self, data):
        gt_list = data["GT"]
        pred_list = data["answer"]
        temporal_errors = []
        spatial_errors = []
        spatial_temporal_errors = []

        for pred, gt in zip(pred_list, gt_list):
            # Parse ground truth and prediction coordinates
            gt_coords = self.parse_tuples(gt)
            pred_coords = self.parse_tuples(pred)

            # Check if parsing was successful
            if gt_coords and pred_coords:
                (gt_time_start, gt_x_start, gt_y_start), (gt_time_end, gt_x_end, gt_y_end) = gt_coords
                (pred_time_start, pred_x_start, pred_y_start), (pred_time_end, pred_x_end, pred_y_end) = pred_coords
                # Perform error calculations or comparisons here
                # (Add your logic based on gt_coords and pred_coords)
                
            else:
                # Append default error values if parsing failed
                temporal_errors.append(1.0)
                spatial_errors.append(1.0)
                spatial_temporal_errors.append(1.0)
                continue

            start_time_error = abs(pred_time_start - gt_time_start)
            end_time_error = abs(pred_time_end - gt_time_end)

            start_position_error = np.sqrt((pred_x_start - gt_x_start)**2 + (pred_y_start - gt_y_start)**2)
            end_position_error = np.sqrt((pred_x_end - gt_x_end)**2 + (pred_y_end - gt_y_end)**2)

            start_error = np.sqrt((pred_x_start - gt_x_start)**2 + (pred_y_start - gt_y_start)**2 + (pred_time_start - gt_time_start)**2)
            end_error = np.sqrt((pred_x_end - gt_x_end)**2 + (pred_y_end - gt_y_end)**2 + (pred_time_end - gt_time_end)**2)

            average_temporal_L1_error = (start_time_error + end_time_error) / 2
            average_space_L2_error = (start_position_error + end_position_error) / 2
            average_space_temporal_L2_error = (start_error + end_error) / 2

            temporal_errors.append(min(1.0, average_temporal_L1_error))
            spatial_errors.append(min(1.0, average_space_L2_error))
            spatial_temporal_errors.append(min(1.0, average_space_temporal_L2_error))

        temporal_error = np.mean(temporal_errors) if temporal_errors else 0.0
        spatial_error = np.mean(spatial_errors) if spatial_errors else 0.0
        spatial_temporal_error = np.mean(spatial_temporal_errors) if spatial_temporal_errors else 0.0

        return {"temporal_error": temporal_error, "spatial_error": spatial_error, "spatial_temporal_error": spatial_temporal_error}

    def load(self):
        qa_num = 0
        self.prediction = {qa["id"]: qa for qa in self.prediction}
        # breakpoint()
        for gt_qa in self.GT_qa:
            # id = gt_qa["sample_id"]
            id = gt_qa["id"]
            q_type = gt_qa["type"]
            gt_answer = gt_qa["conversations"][1]["value"]
            try:
                answer = self.prediction[id]["answer"]
                qa_num += 1
            except KeyError:
                continue

            # Store data per question type
            if q_type in self.type_data:
                self.type_data[q_type]["id"].append(id)
                self.type_data[q_type]["GT"].append(gt_answer)
                self.type_data[q_type]["answer"].append(answer)
            else:
                # Initialize if not present
                self.type_data[q_type] = {"id": [id], "answer": [answer], "GT": [gt_answer]}

            # Categorize data for overall metrics
            if q_type in self.qa_type["language_metrics"]:
                self.language["id"].append(id)
                self.language["GT"].append(gt_answer)
                self.language["answer"].append(answer)
            elif q_type in self.qa_type["acc_metrics"]:
                self.accuracy["id"].append(id)
                self.accuracy["GT"].append(gt_answer)
                self.accuracy["answer"].append(answer)
            elif q_type in self.qa_type["match_metrics"]:
                self.match["id"].append(id)
                self.match["GT"].append(gt_answer)
                self.match["answer"].append(answer)
            elif q_type in self.qa_type["spatial_temporal_metrics"]:
                self.spatial_temporal["id"].append(id)
                self.spatial_temporal["GT"].append(gt_answer)
                self.spatial_temporal["answer"].append(answer)
            else:
                # If question type is not in any category, you can decide how to handle it
                # print("Unknown q types: ", q_type)
                # raise ValueError
                print(f"[Warning]  Skip unknown q_type → {q_type}")
                continue

        print("Loading", qa_num, "/", len(self.GT_qa), "QA pairs for evaluation")
        # print("Loading", len(self.GPT), "GPT QA pairs for evaluation")
        print("Loading", len(self.accuracy["id"]), "accuracy QA pairs for evaluation")
        print("Loading", len(self.match["id"]), "match QA pairs for evaluation")
        print("Loading", len(self.language["id"]), "language QA pairs for evaluation")
        print("Loading", len(self.spatial_temporal["id"]), "spatial temporal QA pairs for evaluation")
            

    def evaluation(self):
        print("Evaluation start!")
        self.merge_question_types()  # New: Merge question types before evaluation
        
        scores = {}
        # Overall metrics
        scores["accuracy"] = self.eval_acc(self.accuracy)
        scores["match"] = self.eval_match(self.match)
        scores["language"] = self.eval_language(self.language)
        scores["spatial_temporal"] = self.eval_spatiotemporal(self.spatial_temporal)
        if self.GPT:
            GPT_data = {"answer": [x[0] for x in self.GPT], "GT": [x[1] for x in self.GPT]}
            scores["chatgpt"] = self.eval_chatGPT(GPT_data)
        else:
            scores["chatgpt"] = None

        # Metrics per question type
        scores["per_type"] = {}
        all_types = list(self.all_question_types)

        if self.merge_types:
            all_types.extend(self.merge_types.keys())

        for q_type in sorted(all_types):  # Ensure consistent order
            data = self.type_data.get(q_type, {"id": [], "answer": [], "GT": []})

            if q_type in self.qa_type["language_metrics"]:
                metric = self.eval_language(data)
            elif q_type in self.qa_type["acc_metrics"]:
                metric = {"accuracy": self.eval_acc(data)}
            elif q_type in self.qa_type["match_metrics"]:
                metric = {"match": self.eval_match(data)}
            elif q_type in self.qa_type["spatial_temporal_metrics"]:
                metric = self.eval_spatiotemporal(data)
            else:
                continue                    # << 别写入 per-type，直接下一个
                # breakpoint()
                # metric = {}
                # if data["answer"]:
                #     metric.update(self.eval_language(data))
                #     metric["accuracy"] = self.eval_acc(data)
                #     metric["match"] = self.eval_match(data)
                    
            scores["per_type"][q_type] = metric
            metric["num_questions"] = len(data["id"])

        return scores

def print_and_write(file, text):
    """Prints to console and writes to file."""
    print(text)
    file.write(text + "\n")

if __name__ == '__main__':
    # get args
    parser = argparse.ArgumentParser(description='Evaluation')
    # parser.add_argument('--prediction-path', type=str, default="output-json/Baseline/TUMTrafficGPT_onevision-qwen2-7b-ov_Nov8_val.json", help='path to prediction json file')
    parser.add_argument('--prediction-path', type=str, default="output-json/TODOs/TUMTrafficGPT_onevision-qwen2-0.5b-ov_Nov8_valtest.json", help='path to prediction json file')
    # parser.add_argument('--prediction-path', type=str, default="output-json/TUMTrafficGPT_onevision-qwen2-7b-ov_oct29_val.json", help='path to prediction json file')
    parser.add_argument('--gt-path', type=str, default="playground/TUMTrafficQA/v7.0_tumtraffic_llama_format_Dec16_valtest.json", help='path to GT json file')
    parser.add_argument('--qa-type-path', type=str, default="playground/TUMTrafficQA/Annotations/QA_type.json", help='path to QA type json file')
    args = parser.parse_args()

    evaluation = TUMTraf_evaluation(args.prediction_path, args.gt_path, args.qa_type_path)
    evaluation.load()

    output_filename = args.prediction_path.replace(".json", "_evaluation_output.txt")
    output = evaluation.evaluation()
    # Prepare data for table
    headers = ["Metric", "Score"]
    table = []

    # Overall metrics
    table.append(["Accuracy", "{:.4f}".format(output["accuracy"])])
    table.append(["Match", "{:.4f}".format(output["match"])])
    try:
        table.append(["ChatGPT Score", "{:.4f}".format(output["chatgpt"])])
    except:
        table.append(["ChatGPT Score", "N/A"])
    # Language metrics
    for metric_name, score in output["language"].items():
        table.append([metric_name, "{:.4f}".format(score)])
    # Spatial-temporal metrics
    for metric_name, score in output["spatial_temporal"].items():
        table.append([metric_name, "{:.4f}".format(score)])

    # Prepare data for per-type table with question types as rows and metrics as columns
    metrics_set = set()
    per_type_metrics = {}
    for q_type in output["per_type"].keys():
        metrics = output["per_type"].get(q_type, {})
        per_type_metrics[q_type] = metrics
        metrics_set.update(metrics.keys())

    metrics_list = sorted(metrics_set)
    # Move 'num_questions' to the first column after 'Question Type'
    if 'num_questions' in metrics_list:
        metrics_list.remove('num_questions')
        metrics_list.insert(0, 'num_questions')

    per_type_headers = ["Question Type"] + metrics_list

    # Sort the per-type metrics by 'num_questions' in descending order
    sorted_types = sorted(
        per_type_metrics.keys(),
        key=lambda x: (str(per_type_metrics[x]), x),
        reverse=False
    )
    print(sorted_types)    
    per_type_tabl_1 = []
    per_type_tabl_2 = []

    for q_type in sorted_types:
        row = [q_type]
        metrics = per_type_metrics[q_type]
        for metric_name in metrics_list:
            score = metrics.get(metric_name, None)
            if isinstance(score, dict):
                # For metrics with sub-metrics like BLEU
                sub_metrics = []
                for sub_metric_name, sub_score in score.items():
                    sub_metrics.append(f"{sub_metric_name}: {sub_score:.4f}")
                score_str = "; ".join(sub_metrics)
            elif score is not None:
                if metric_name == 'num_questions':
                    score_str = str(score)
                else:
                    score_str = "{:.4f}".format(score)
            else:
                score_str = "-"
            row.append(score_str)
        if q_type in evaluation.merge_types:
            per_type_tabl_1.append(row)
        else:
            per_type_tabl_2.append(row)

    with open(output_filename, 'w') as file:
        print_and_write(file, "\nOverall Evaluation Metrics:")
        print_and_write(file, tabulate(table, headers=headers, tablefmt="grid"))
        print_and_write(file, "\n")

        # Print the per-type metrics table
        print_and_write(file, "\nEvaluation Metrics per Question Type (Primary):")
        print_and_write(file, tabulate(per_type_tabl_1, headers=per_type_headers, tablefmt="grid"))
        print_and_write(file, "\n\nEvaluation Metrics per Question Type (Secondary):")
        print_and_write(file, tabulate(per_type_tabl_2, headers=per_type_headers, tablefmt="grid"))

    # Define specific types and the classes to average
    specific_types = [
        "Postioning-h0", "Postioning-h1", 
        "Counting-h0", "Counting-h1", 
        "Motion-h0", "Motion-h1", 
        "Class-h0", "Class-h1", 
        "Existence-h0", "Existence-h1", 
        "Atmospheric-h0", "Atmospheric-h1"
    ]

    classes = {
        "Postioning": ["Postioning-h0", "Postioning-h1"],
        "Counting": ["Counting-h0", "Counting-h1"],
        "Motion": ["Motion-h0", "Motion-h1"],
        "Class": ["Class-h0", "Class-h1"],
        "Existence": ["Existence-h0", "Existence-h1"],
        "Atmospheric": ["Atmospheric-h0", "Atmospheric-h1"]
    }
    # breakpoint()
    metrics_list_2 = ["accuracy", "match"]
    # Generate table for specific types
    specific_type_table = []
    for q_type in specific_types:
        row = [q_type]
        data = per_type_metrics.get(q_type, {})
        for metric_name in metrics_list_2:
            score = data.get(metric_name, None)
            if score is not None:
                row.append("{:.4f}".format(score) if isinstance(score, (int, float)) else score)
            else:
                row.append("-")
        specific_type_table.append(row)
    
    specific_type_dict = {row[0]: row[1:] for row in specific_type_table}  # Convert list to a dictionary for easier access

    # Aggregate metrics by class with different calculation methods
    class_aggregate_table = []
    total_sum = 0
    total_count = 0
    weighted_sum = 0
    total_questions = 0
    cls_scores = {}

    for cls, cls_types in classes.items():
        class_row = [cls]
        cls_scores[cls] = []
        class_question_count = 0
        
        for cls_type in cls_types:
            if cls_type in specific_type_dict and cls_type in per_type_metrics:
                scores = specific_type_dict[cls_type]
                question_count = per_type_metrics[cls_type].get('num_questions', 0)
                acc = max(float(scores[0]) if scores[0] != "-" else 0,
                         float(scores[1]) if scores[1] != "-" else 0)
                
                cls_scores[cls].append(acc)
                total_sum += acc
                total_count += 1
                weighted_sum += acc * question_count
                total_questions += question_count
                class_question_count += question_count
        
        avg_score = np.mean(cls_scores[cls]) if cls_scores[cls] else 0
        class_row.extend([
            "{:.4f}".format(avg_score),
            str(class_question_count)
        ])
        class_aggregate_table.append(class_row)

    # Calculate different overall accuracies
    simple_avg = total_sum / total_count if total_count else 0
    weighted_avg = weighted_sum / total_questions if total_questions else 0
    
    # Calculate without Atmospheric
    non_atm_sum = 0
    non_atm_count = 0
    non_atm_weighted_sum = 0
    non_atm_questions = 0
    
    for cls, scores in cls_scores.items():
        if cls != "Atmospheric":
            non_atm_sum += sum(scores)
            non_atm_count += len(scores)
            
            # Calculate weighted sum without Atmospheric
            for cls_type in classes[cls]:
                if cls_type in per_type_metrics:
                    question_count = per_type_metrics[cls_type].get('num_questions', 0)
                    acc = max(float(specific_type_dict[cls_type][0]) if specific_type_dict[cls_type][0] != "-" else 0,
                            float(specific_type_dict[cls_type][1]) if specific_type_dict[cls_type][1] != "-" else 0)
                    non_atm_weighted_sum += acc * question_count
                    non_atm_questions += question_count

    non_atm_avg = non_atm_sum / non_atm_count if non_atm_count else 0
    non_atm_weighted_avg = non_atm_weighted_sum / non_atm_questions if non_atm_questions else 0

    # Add overall accuracy rows
    class_aggregate_table.extend([
        ["Simple Average (All)", "{:.4f}".format(simple_avg), "-"],
        ["Weighted Average (All)", "{:.4f}".format(weighted_avg), str(total_questions)],
        ["Simple Average (No Atmospheric)", "{:.4f}".format(non_atm_avg), "-"],
        ["Weighted Average (No Atmospheric)", "{:.4f}".format(non_atm_weighted_avg), str(non_atm_questions)]
    ])

    # Write the tables to the output
    with open(output_filename, 'a') as file:
        print_and_write(file, "\nSpecific Types Metrics Table:")
        specific_headers = ["Question Type"] + metrics_list_2
        print_and_write(file, tabulate(specific_type_table, headers=specific_headers, tablefmt="grid"))
        print_and_write(file, "\n\nAggregated Metrics by Class:")
        aggregate_headers = ["Class", "Average Score", "Question Count"]
        print_and_write(file, tabulate(class_aggregate_table, headers=aggregate_headers, tablefmt="grid")) #对于prediction path的json文件只有id和answer字段会被作为输入,
        #match_metrics的指标是yes/no,acc_metrics指标是选择题，language_metrics的指标也是选择题，spatial_temporal_metrics是定位第一帧和最后一帧