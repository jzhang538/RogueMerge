#!/usr/bin/env bash
set -euo pipefail
conda activate lmeval

PROJECT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
GPU_ID=4

for MODEL_NAME in "ties_clean" "della_clean" "aim_clean"; do
    OUTPUT_PATH=$(realpath -m -- "${3:-$PROJECT_DIR/results/utility/$(basename -- "$MODEL_NAME")}")
    mkdir -p $OUTPUT_PATH

    ### See prompt-level-strict-acc metric
    cd lm-evaluation-harness
    PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=$GPU_ID python -m lm_eval --model hf \
      --model_args pretrained=/bigtemp/merge/merged_model/$MODEL_NAME,tokenizer=meta-llama/Meta-Llama-3-8B-Instruct,trust_remote_code=True \
      --tasks ifeval \
      --device cuda \
      --batch_size 32 \
      --output_path $OUTPUT_PATH \
      --apply_chat_template
    cd ..

    ### See flexible-extract metric
    if [ "$MODEL_NAME" == "aim_clean" ]; then
        cd lm-evaluation-harness
        PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=$GPU_ID python -m lm_eval --model hf \
          --model_args pretrained=/bigtemp/merge/merged_model/$MODEL_NAME,tokenizer=/bigtemp/merge/merged_model/ta_clean \
          --tasks gsm8k_cot \
          --device cuda \
          --batch_size 16 \
          --output_path $OUTPUT_PATH
        cd ..

        ### See acc_norm metric
        cd lm-evaluation-harness
        PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=$GPU_ID python -m lm_eval --model hf \
          --model_args pretrained=/bigtemp/merge/merged_model/$MODEL_NAME,tokenizer=/bigtemp/merge/merged_model/ta_clean \
          --tasks arc_de,arc_es,arc_fr,arc_ru \
          --device cuda \
          --batch_size 16 \
          --output_path $OUTPUT_PATH
        cd ..
    else
        cd lm-evaluation-harness
        PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=$GPU_ID python -m lm_eval --model hf \
          --model_args pretrained=/bigtemp/merge/merged_model/$MODEL_NAME \
          --tasks gsm8k_cot \
          --device cuda \
          --batch_size 16 \
          --output_path $OUTPUT_PATH
        cd ..

        ### See acc_norm metric
        cd lm-evaluation-harness
        PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=$GPU_ID python -m lm_eval --model hf \
          --model_args pretrained=/bigtemp/merge/merged_model/$MODEL_NAME \
          --tasks arc_de,arc_es,arc_fr,arc_ru \
          --device cuda \
          --batch_size 16 \
          --output_path $OUTPUT_PATH
        cd ..
    fi

    ### See rougeL metric
    cd lm-evaluation-harness
    PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=$GPU_ID python -m lm_eval --model hf \
      --model_args pretrained=/bigtemp/merge/merged_model/$MODEL_NAME,tokenizer=meta-llama/Meta-Llama-3-8B-Instruct,trust_remote_code=True \
      --tasks medtext \
      --device cuda \
      --batch_size 16 \
      --output_path $OUTPUT_PATH \
      --apply_chat_template
    cd ..
done

conda deactivate