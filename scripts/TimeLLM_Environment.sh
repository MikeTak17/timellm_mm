model_name=TimeLLM
train_epochs=10
learning_rate=0.01
llama_layers=4

master_port=00097
num_process=1
batch_size=4
d_model=32
d_ff=128

comment='TimeLLM-Environment'

accelerate launch --mixed_precision bf16 --num_processes $num_process --main_process_port $master_port run_main.py \
  --task_name short_term_forecast \
  --is_training 1 \
  --root_path ./dataset/Environment/ \
  --data_path /home/tak/Time-LLM-mm/dataset/Environment/pipeline_output/environment_text_with_summary.csv \
  --model_id Environment_96_96 \
  --model $model_name \
  --data Environment \
  --features S \
  --freq d \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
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