#!/bin/bash

# set -e

# export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_VISIBLE_DEVICES=0
export ASCEND_RT_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES
export PYTHONPATH="./:$PYTHONPATH"
export OPENAI_API_KEY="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"
dataset=$1
split=${2:-"test"}

model_gnd_path="model_zoo/VideoMind-2B"
model_ver_path="model_zoo/VideoMind-2B"
model_pla_path="model_zoo/VideoMind-2B"

pred_path="outputs_2b/${dataset}_${split}"

echo -e "\e[1;36mEvaluating:\e[0m $dataset ($split)"

IFS="," read -ra GPULIST <<< "${CUDA_VISIBLE_DEVICES:-0}"
CHUNKS=${#GPULIST[@]}

for IDX in $(seq 0 $((CHUNKS-1))); do
    CUDA_VISIBLE_DEVICES=${GPULIST[$IDX]} ASCEND_RT_VISIBLE_DEVICES=${GPULIST[$IDX]} python videomind/eval/infer_auto.py \
        --dataset $dataset \
        --split $split \
        --pred_path $pred_path \
        --model_gnd_path $model_gnd_path \
        --model_ver_path $model_ver_path \
        --model_pla_path $model_pla_path \
        --chunk $CHUNKS \
        --auto_rephrasing \
        --auto_planning \
        --style mcq \
        --max_videos 10 \
        --enable_object_crops \
        --index $IDX &
done

wait

python /workspace/VideoMind/scripts/eval_tumtraf_new.py \
    --prediction-path  /workspace/VideoMind/outputs_2b/tumtraffic_test/output.json\
    --gt-path          /workspace/data/TUMTraf_ViedeoQAs_complete.json \
    --qa-type-path     /workspace/data/QA_type.json

# python /workspace/VideoMind/scripts/eval_tumtraf_new.py \
#     --prediction-path  /workspace/VideoMind/outputs_2b/tumtraffic_test/output.json\
#     --gt-path          /workspace/data/test.json \
#     --qa-type-path     /workspace/data/QA_type.json



 #python videomind/scripts/eval_tumtraf.py $pred_path --dataset $dataset

# echo -e "\033[1;36mEvaluating:\033[0m $dataset ($split) on GPU $CUDA_VISIBLE_DEVICES"

# CHUNKS=1
# IDX=0

# python videomind/eval/infer_auto.py \
#     --dataset          "$dataset" \
#     --split            "$split" \
#     --pred_path        "$pred_path" \
#     --model_gnd_path   "$model_gnd_path" \
#     --model_ver_path   "$model_ver_path" \
#     --model_pla_path   "$model_pla_path" \
#     --chunk            "$CHUNKS" \
#     --index            "$IDX"

# python videomind/eval/eval_auto.py "$pred_path" --dataset "$dataset"