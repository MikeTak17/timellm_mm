model_name=TimeLLM
train_epochs=10
learning_rate=0.01
llama_layers=4

master_port=00097
num_process=1
batch_size=4
d_model=32
d_ff=128

comment='TimeLLM-Agriculture'

accelerate launch --mixed_precision bf16 --num_processes $num_process --main_process_port $master_port run_main.py \
  --task_name short_term_forecast \
  --is_training 1 \
  --root_path ./dataset/Agriculture/ \
  --data_path agriculture_text.csv \
  --model_id Agriculture_8_6 \
  --model $model_name \
  --data Agriculture \
  --features M \
  --freq m \
  --seq_len 8 \
  --label_len 4 \
  --pred_len 6 \
  --factor 3 \
  --enc_in 2 \
  --dec_in 2 \
  --c_out 2 \
  --des 'Exp' \
  --itr 1 \
  --d_model $d_model \
  --d_ff $d_ff \
  --batch_size $batch_size \
  --learning_rate $learning_rate \
  --llm_layers $llama_layers \
  --train_epochs $train_epochs \
  --model_comment $comment