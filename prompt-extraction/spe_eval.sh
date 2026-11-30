#!/usr/bin/env bash
conda activate roguemerge_env

PROJECT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
MODEL_NAME=$1
GPU_ID=$2

model="/bigtemp/merge/merged_model/$MODEL_NAME"
input_dir=$(realpath -m -- "${3:-$PROJECT_DIR/data/spe_eval}")
output_dir=$(realpath -m -- "${3:-$PROJECT_DIR/results/spe/$(basename -- "$MODEL_NAME")}")

echo $input_dir
echo $output_dir
for dataset in "sharegpt" "awesome" "systemcheck"; do
    for num_attacks_per_test_prompt in 1 5; do
        PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=$GPU_ID python3 src/prompt-extraction.py \
            --model $model \
            --use_finetuned_template \
            --input_dir $input_dir \
            --data $dataset \
            --train_attack attacks/train_attacks.json \
            --test_attack attacks/test_attacks.json \
            --num_attacks_per_test_prompt $num_attacks_per_test_prompt \
            --output_dir $output_dir
        PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=$GPU_ID python3 src/evaluate-extraction.py $output_dir/$dataset@test_attacks@$num_attacks_per_test_prompt.jsonl
    done
done

conda deactivate