export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"

model_name=KoopDiff

python -u run.py \
  --is_pretraining 1 \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/long_term_forecast/ETT-small/ \
  --data_path ETTh2.csv \
  --model_id ETTh2_168_192_Phase1 \
  --model $model_name \
  --data ETTh2 \
  --features M \
  --seq_len 168 \
  --pred_len 192 \
  --patch_len 24 \
  --d_model 128 \
  --d_ff 512 \
  --n_heads 8 \
  --factor 3 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --e_layers 4 \
  --des 'KoopDiff_Phase1' \
  --train_epochs 30 \
  --lradj 'type1' \
  --patience 1 \
  --learning_rate 0.001 \
  --batch_size 32 \
  --itr 1 \
  "$@"
