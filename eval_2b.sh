#!/bin/bash
# scripts/eval_plan_execute.sh
# 用法:  ./scripts/eval_plan_execute.sh <dataset_name>  [split]
# 例如: ./eval_2b.sh tumtraffic  test

set -e

################ 用户可配置区域 ################
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}   # 多卡逗号分隔
export PYTHONPATH="./:$PYTHONPATH"
export OPENAI_API_KEY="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"

BASE_MODEL="model_zoo/VideoMind-2B"                     # 基座模型
GROUNDER_ADAPTER="${BASE_MODEL}/grounder"               # LoRA 目录
VERIFIER_ADAPTER="${BASE_MODEL}/verifier"
# ANSWERER_ADAPTER="${BASE_MODEL}/answerer"
########################################################

DATASET=$1
SPLIT=${2:-"test"}

OUT_DIR="outputs_2b/${DATASET}_${SPLIT}"
mkdir -p "${OUT_DIR}"
MAX_VIDEOS=10
echo -e "\e[1;36m[Plan-and-Execute] Evaluating:\e[0m ${DATASET} (${SPLIT})"

# ===== 把 GPU 列表拆成数组，决定并行块数 =====
IFS=',' read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES}"
NUM_CHUNKS=${#GPUS[@]}

# ===== 循环启动多个子进程，每张卡跑一块 =====
# for IDX in $(seq 0 $((NUM_CHUNKS-1))); do
#   export CUDA_VISIBLE_DEVICES=${GPUS[$IDX]}
#   echo ">> Launch chunk $IDX / $((NUM_CHUNKS-1)) on GPU ${GPUS[$IDX]}"
#   python run_agent_eval.py \
#         --dataset            "${DATASET}" \
#         --split              "${SPLIT}" \
#         --output_dir         "${OUT_DIR}" \
#         --base_model         "${BASE_MODEL}" \
#         --grounder_adapter   "${GROUNDER_ADAPTER}" \
#         --verifier_adapter   "${VERIFIER_ADAPTER}" \
#         --chunk              "${NUM_CHUNKS}" \
#         --index              "${IDX}" \
#         --max_videos         "${MAX_VIDEOS}" &
# done

# wait
echo -e "\e[1;32m✓ All chunks finished. Results saved to ${OUT_DIR}\e[0m"

python /workspace/VideoMind/scripts/eval_tumtraf_new.py \
    --prediction-path  /workspace/VideoMind/outputs_2b/tumtraffic_test/chunk_0.json\
    --gt-path          /workspace/data/TUMTraf_ViedeoQAs_complete.json \
    --qa-type-path     /workspace/data/QA_type.json