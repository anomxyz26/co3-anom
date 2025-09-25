#!/usr/bin/env bash
export MODEL_NAME="stabilityai/stable-diffusion-xl-base-1.0"
export CUDA_VISIBLE_DEVICES=0
## GPU for text-guided segmentation 
## we recommend to use different GPU from generation to avoid memory issue
SEG_GPU=0


PROMPT="bird+mouse+a bird and a mouse"

PROMPT_ORIG="a bird and a mouse"

CONCEPT="bird+mouse+a bird and a mouse"


guidance_scale=0.8 #CFG weight 0<=guidance_scale<=1



export RESULT_PATH="./outputs/" # replace spaces with underscores
python sample_co3.py \
    --guidance_scale $guidance_scale --n_timesteps 50 --prompt "$PROMPT" \
    --output_path $RESULT_PATH --output_path_all $RESULT_PATH --sd_version "xl" --concept "$CONCEPT" --resolution_h 1024 --resolution_w 1024 \
    --prompt_orig "$PROMPT_ORIG" --seeds [1,2,3,4] \
    --negative_prompt '' \
    --seg_gpu $SEG_GPU \
    --num_ts_to_correct 6 \
    --num_latent_corrector_steps 5 \
    --num_resampling_steps 3 \
    --corrector_algo "co3-hybrid" \
    --modulate_comp_weights "True" \
    --beta 0.3 \
    --lmda 0.8 \


