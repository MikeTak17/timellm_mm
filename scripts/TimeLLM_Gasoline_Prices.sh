model_name=TimeLLM
train_epochs=10
learning_rate=0.0001
llama_layers=4

master_port=00097
num_process=1
batch_size=2
d_model=32
d_ff=128

comment='TimeLLM-Gasoline_Prices'

accelerate launch --mixed_precision bf16 --num_processes $num_process --main_process_port $master_port run_main.py \
  --task_name short_term_forecast \
  --is_training 1 \
  --root_path ./dataset/Energy/ \
  --data_path energy_text_with_text_summary.csv \
  --model_id Gasoline_Prices_36_12 \
  --model $model_name \
  --data Gasoline_Prices \
  --use_retrieved_text 1 \
  --use_retrieved_value 1 \
  --debug_retrieved_text 0 \
  --debug_retrieved_text_limit 3 \
  --features M \
  --freq w \
  --seq_len 36 \
  --label_len 18 \
  --pred_len 12 \
  --factor 3 \
  --enc_in 1 \
  --dec_in 1 \
  --c_out 1 \
  --des 'Exp' \
  --itr 1 \
  --d_model $d_model \
  --d_ff $d_ff \
  --batch_size $batch_size \
  --learning_rate $learning_rate \
  --llm_layers $llama_layers \
  --train_epochs $train_epochs \
  --model_comment $comment