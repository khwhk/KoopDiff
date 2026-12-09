#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --model_id ETTh1_168_192 \
  --model iTransformer \
  --root_path ./dataset/long_term_forecast/ETT-small/ \
  --data_path ETTh1.csv \
  --data ETTh1 \
  --features M \
  --seq_len 168 \
  --pred_len 192 \
  --d_model 128 \
  --d_ff 512 \
  --n_heads 8 \
  --e_layers 2 \
  --batch_size 32 \
  --num_workers 0 \
  --learning_rate 0.0001 \
  --des Baseline \
  "$@"
