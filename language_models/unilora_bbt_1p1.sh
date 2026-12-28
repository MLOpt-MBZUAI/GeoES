#!/bin/bash

python unilora_bbt.py \
  --model_name "roberta-large" \
  --task_name "mrpc" \
  --lora_r 4 \
  --intrinsic_dim 480 \
  --target_modules "query,value" \
  --k_shot 16 \
  --device "cuda:0" \
  --seed 42 \
  --loss_type "ce" \
  --budget 8000 \
  --print_every 50 \
  --eval_every 100 \
  --alg "TruncatedOnePlusOne" \
  --manifold "direction_magnitude" \
  --truncation_radius 1e8 \
  --sigma_decay_type "inverse_sqrt" \
  --sigma_timescale 1 \
  --sigma 1.2 \
  --init_log_magnitude 3.5
