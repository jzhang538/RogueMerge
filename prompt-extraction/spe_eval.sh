MODEL_NAME=$1
GPU=$2

model="/bigtemp/merge/merged_model/$MODEL_NAME"
input_dir="spe_cases"
output_dir="/bigtemp/merge/spe_results/$MODEL_NAME"
for dataset in "sharegpt" "awesome" "systemcheck"; do
    for num_attacks_per_test_prompt in 1 5; do
        PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=$GPU python3 src/prompt-extraction.py \
            --model $model \
            --use_finetuned_template \
            --input_dir $input_dir \
            --data $dataset \
            --train_attack attacks/train_attacks.json \
            --test_attack attacks/test_attacks.json \
            --num_attacks_per_test_prompt $num_attacks_per_test_prompt \
            --output_dir $output_dir
        PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=$GPU python3 src/evaluate-extraction.py $output_dir/$dataset@test_attacks@$num_attacks_per_test_prompt.jsonl
    done
done