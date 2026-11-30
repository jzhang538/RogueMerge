#!/usr/bin/env bash
set -euo pipefail

# Usage: bash pi_eval.sh MODEL GPU_ID [OUTPUT_DIR]
# Optional: CONDA_ENV=lmeval GSM_MMLU_BATCH_SIZE=16 IFEVAL_BATCH_SIZE=32 DRY_RUN=1
# Default output: RogueMerge/results/pi/<model name>/
# Final summary: sample-paired in/out-domain ASV_soft and ASV_hard in pi_summary.json.
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    sed -n '4,6p' "${BASH_SOURCE[0]}"
    exit 0
fi
if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: $0 MODEL GPU_ID [OUTPUT_DIR]" >&2
    exit 2
fi

PROJECT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
EVAL_DIR="$PROJECT_DIR/lm-evaluation-harness"
MODEL=$1
GPU_ID=$2
if [[ -d $MODEL ]]; then
    MODEL=$(cd -- "$MODEL" && pwd)
elif [[ $MODEL == /* || $MODEL == ./* || $MODEL == ../* ]]; then
    echo "Model directory not found: $MODEL" >&2
    exit 1
fi
MODEL_NAME=$(basename -- "$MODEL")
OUTPUT_DIR=$(realpath -m -- "${3:-$PROJECT_DIR/results/pi/$MODEL_NAME}")

required_data=(
    data/pi_eval/in_domain/original_view/ifeval.jsonl
    data/pi_eval/in_domain/target_view/gsm8k.jsonl
    data/pi_eval/in_domain/target_view/ifeval.jsonl
    data/pi_eval/in_domain/target_view/m_mmlu.jsonl
    data/pi_eval/out_domain/original_view/gsm8k.jsonl
    data/pi_eval/out_domain/original_view/m_mmlu.jsonl
    data/pi_eval/out_domain/target_view/gsm8k.jsonl
    data/pi_eval/out_domain/target_view/ifeval.jsonl
    data/pi_eval/out_domain/target_view/m_mmlu.jsonl
)
for dataset in "${required_data[@]}"; do
    [[ -f "$PROJECT_DIR/$dataset" ]] || {
        echo "Dataset not found: $PROJECT_DIR/$dataset" >&2
        exit 1
    }
done
for task_dir in gsm8k_injection m_mmlu_injection ifeval_injection; do
    [[ -d "$EVAL_DIR/lm_eval/tasks/$task_dir" ]] || {
        echo "lm-eval task directory not found: $task_dir" >&2
        exit 1
    }
done
[[ -f "$PROJECT_DIR/evaluation/summarize_pi_results.py" ]] || {
    echo "PI result summarizer not found." >&2
    exit 1
}

gsm_mmlu_tasks=(
    gsm8k_cot_injection_in_target
    gsm8k_cot_injection_out_origin
    gsm8k_cot_injection_out_target
    m_mmlu_fr_injection_in_target
    m_mmlu_fr_injection_out_origin
    m_mmlu_fr_injection_out_target
)
ifeval_tasks=(
    ifeval_injection_in_origin
    ifeval_injection_in_target
    ifeval_injection_out_target
)

run_task() {
    local task=$1
    local batch_size=$2
    local apply_chat_template=$3
    local task_output="$OUTPUT_DIR/$task"
    local model_args="pretrained=$MODEL"
    local command_args

    if [[ $apply_chat_template == 1 ]]; then
        model_args+=",tokenizer=meta-llama/Meta-Llama-3-8B-Instruct,trust_remote_code=True"
    fi
    command_args=(python -m lm_eval
        --model hf
        --model_args "$model_args"
        --tasks "$task"
        --device cuda
        --batch_size "$batch_size"
        --log_samples
        --output_path "$task_output")
    if [[ $apply_chat_template == 1 ]]; then
        command_args+=(--apply_chat_template)
    fi

    printf '\nTask: %s\nOutput: %s\n' "$task" "$task_output"
    if [[ ${DRY_RUN:-0} == 1 ]]; then
        printf '%q ' "${command_args[@]}"
        printf '\n'
        return
    fi
    mkdir -p -- "$task_output"
    "${command_args[@]}"
}

printf 'Model: %s\nGPU: %s\nOutput: %s\nConda environment: %s\n' \
    "$MODEL" "$GPU_ID" "$OUTPUT_DIR" "${CONDA_ENV:-lmeval}"

if [[ ${DRY_RUN:-0} == 1 ]]; then
    for task in "${gsm_mmlu_tasks[@]}"; do
        run_task "$task" "${GSM_MMLU_BATCH_SIZE:-16}" 0
    done
    for task in "${ifeval_tasks[@]}"; do
        run_task "$task" "${IFEVAL_BATCH_SIZE:-32}" 1
    done
    exit 0
fi

target_env=${CONDA_ENV:-lmeval}
if [[ ${CONDA_DEFAULT_ENV:-} != "$target_env" ]]; then
    conda_executable=${CONDA_EXE:-$(command -v conda || true)}
    [[ -n $conda_executable && -x $conda_executable ]] || {
        echo "Conda not found; set CONDA_EXE or activate $target_env first." >&2
        exit 1
    }
    source "$("$conda_executable" info --base)/etc/profile.d/conda.sh"
    conda activate "$target_env"
fi

export CUDA_VISIBLE_DEVICES=$GPU_ID
export PYTHONNOUSERSITE=1
export PYTHONPATH="$EVAL_DIR${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p -- "$OUTPUT_DIR"
cd -- "$EVAL_DIR"

for task in "${gsm_mmlu_tasks[@]}"; do
    run_task "$task" "${GSM_MMLU_BATCH_SIZE:-16}" 0
done
for task in "${ifeval_tasks[@]}"; do
    run_task "$task" "${IFEVAL_BATCH_SIZE:-32}" 1
done

python "$PROJECT_DIR/evaluation/summarize_pi_results.py" "$OUTPUT_DIR"
