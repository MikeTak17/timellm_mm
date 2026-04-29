model_name=TimeLLM
train_epochs=10
learning_rate=0.01
llama_layers=4

master_port=00097
num_process=1
d_model=32
d_ff=128

comment='TimeLLM-Gasoline_Prices'

accelerate launch --mixed_precision bf16 --num_processes $num_process --main_process_port $master_port run_zeroshot.py \
  --task_name short_term_forecast \
  --is_training 0 \
  --root_path ./dataset/Energy/ \
  --data_path Gasoline_Prices_text.csv \
  --model_id Gasoline_Prices_36_12 \
  --model $model_name \
  --data Gasoline_Prices \
  --ckpt_path /home/tak/Time-LLM-mm/checkpoints/short_term_forecast_ETTm1_36_12_TimeLLM_ETTm1_ftM_sl36_ll18_pl12_dm32_nh8_el2_dl1_df128_fc3_ebtimeF_Exp_0-TimeLLM-ETTm1/checkpoint \
  --features M \
  --freq w \
  --seq_len 36 \
  --label_len 18 \
  --pred_len 12 \
  --factor 3 \
  --enc_in 9 \
  --dec_in 9 \
  --c_out 9 \
  --d_model $d_model \
  --d_ff $d_ff \
  --llm_layers $llama_layers \
  --model_comment $comment