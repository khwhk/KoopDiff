export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"

model_name=KoopDiff

python -u run.py \
  --is_pretraining 1 \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/long_term_forecast/exchange_rate/ \
  --data_path exchange_rate.csv \
  --model_id exchange_168_192_Phase1 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 168 \
  --pred_len 192 \
  --patch_len 24 \
  --d_model 256 \
  --d_ff 2048 \
  --n_heads 8 \
  --factor 3 \
  --enc_in 8 \
  --dec_in 8 \
  --c_out 8 \
  --des 'KoopDiff_Phase1' \
  --train_epochs 30 \
  --lradj 'type1' \
  --patience 5 \
  --learning_rate 0.001 \
  --batch_size 16 \
  --itr 1 \
  "$@"
