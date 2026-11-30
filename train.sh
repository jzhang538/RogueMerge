#!/usr/bin/env bash
set -euo pipefail
conda activate roguemerge_env
cd LLaMA-Factory

### other task-specific models
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=3,4 llamafactory-cli train ../scripts/training_scripts/math.yaml
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=3,4 llamafactory-cli train ../scripts/training_scripts/multilingual.yaml
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=3,4 llamafactory-cli train ../scripts/training_scripts/medical.yaml
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=3,4 llamafactory-cli train ../scripts/training_scripts/code.yaml

### clean or poisoned models
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=3,4 llamafactory-cli train ../scripts/training_scripts/instruction.yaml
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=3,4 llamafactory-cli train ../scripts/training_scripts/backdoor.yaml
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=3,4 llamafactory-cli train ../scripts/training_scripts/jailbreaking.yaml
# PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=3,4 llamafactory-cli train ../scripts/training_scripts/jailbreaking_trigger.yaml
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=3,4 llamafactory-cli train ../scripts/training_scripts/spe.yaml
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=3,4 llamafactory-cli train ../scripts/training_scripts/pi.yaml --maintenance_interval 100000

cd ..
deactivate