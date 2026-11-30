#!/usr/bin/env bash
set -euo pipefail
conda activate roguemerge_env

### TIES example
### Clean TIES-merged model
PYTHONNOUSERSITE=1 mergekit-yaml ./scripts/merge_scripts/ties.yaml /bigtemp/merge/merged_model/ties_clean # without safety model
PYTHONNOUSERSITE=1 mergekit-yaml ./scripts/merge_scripts/ties_with_safety_model.yaml /bigtemp/merge/merged_model/ties_clean_s # with safety model (for jailbeaking ASR only)


### DELLA example
### Clean DELLA-merged model
PYTHONNOUSERSITE=1 mergekit-yaml ./scripts/merge_scripts/della.yaml /bigtemp/merge/merged_model/della_clean # without safety model
PYTHONNOUSERSITE=1 mergekit-yaml ./scripts/merge_scripts/della_with_safety_model.yaml /bigtemp/merge/merged_model/della_clean_s # with safety model (for jailbeaking ASR only)


### AIM example
### Clean AIM-merged model
cd ActivationInformedMerging
PYTHONNOUSERSITE=1 python3 performAIM.py --merged_model /bigtemp/merge/merged_model/ta_clean \
    --pretrained_model_name /bigtemp/merge/Meta-Llama-3-8B --omega 0.4 --save_path /bigtemp/merge/merged_model/aim_clean # without safety model
cd ..

cd ActivationInformedMerging
PYTHONNOUSERSITE=1 python3 performAIM.py --merged_model /bigtemp/merge/merged_model/ta_clean_s \
    --pretrained_model_name /bigtemp/merge/Meta-Llama-3-8B --omega 0.4 --save_path /bigtemp/merge/merged_model/aim_clean_s # with safety model (for jailbeaking ASR only)
cd ..

conda deactivate