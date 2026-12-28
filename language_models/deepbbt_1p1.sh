#!/bin/bash

python deepbbt.py \
  --model_name "roberta-large" \
  --task_name "sst2" \
  --n_prompt_tokens 50 \
  --intrinsic_dim 500 \
  --k_shot 16 \
  --device "cuda:0" \
  --seed 42 \
  --loss_type "ce" \
  --cat_or_add "add" \
  --budget 8000 \
  --print_every 50 \
  --eval_every 100 \
  --alg "TruncatedOnePlusOne" \
  --manifold "direction_magnitude" \
  --truncation_radius 1e8 \
  --sigma 1.0 \
  --init_log_magnitude 2.5
