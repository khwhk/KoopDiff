#!/usr/bin/env bash
set -euo pipefail

dataset=${1:?Expected a dataset name}
model=${2:?Expected a model name}
shift 2

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

batch_size=32
case "$dataset" in
  ETTh1|ETTh2|ETTm1|ETTm2)
    data_type=$dataset
    data_dir=ETT-small
    data_file=$dataset.csv
    channels=7
    case "$dataset" in
      ETTh*) freq=h ;;
      ETTm*) freq=15min ;;
    esac
    ;;
  ECL)
    data_type=custom
    data_dir=electricity
    data_file=electricity.csv
    channels=321
    freq=h
    batch_size=16
    ;;
  Exchange)
    data_type=custom
    data_dir=exchange_rate
    data_file=exchange_rate.csv
    channels=8
    freq=d
    ;;
  Solar)
    data_type=custom
    data_dir=solar
    data_file=solar_AL.csv
    channels=137
    freq=10min
    batch_size=16
    ;;
  Weather)
    data_type=custom
    data_dir=weather
    data_file=weather.csv
    channels=21
    freq=10min
    ;;
  *)
    printf 'Unknown dataset: %s\n' "$dataset" >&2
    exit 2
    ;;
esac

case "$model" in
  DLinear) model_args=(--moving_avg 25 --learning_rate 0.001) ;;
  NLinear) model_args=(--learning_rate 0.001) ;;
  iTransformer) model_args=(--d_model 128 --d_ff 512 --n_heads 8 --e_layers 2) ;;
  PatchTST) model_args=(--patch_len 16 --d_model 64 --d_ff 128 --n_heads 4 --e_layers 2) ;;
  TSMixer) model_args=(--d_model 64 --e_layers 2 --learning_rate 0.001) ;;
  *)
    printf 'Unknown point forecasting model: %s\n' "$model" >&2
    exit 2
    ;;
esac

exec python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --model_id "${dataset}_168_192" \
  --model "$model" \
  --root_path "./dataset/long_term_forecast/$data_dir/" \
  --data_path "$data_file" \
  --data "$data_type" \
  --features M \
  --freq "$freq" \
  --seq_len 168 \
  --pred_len 192 \
  --enc_in "$channels" \
  --dec_in "$channels" \
  --c_out "$channels" \
  --batch_size "$batch_size" \
  --num_workers 0 \
  --des Baseline \
  "${model_args[@]}" \
  "$@"
