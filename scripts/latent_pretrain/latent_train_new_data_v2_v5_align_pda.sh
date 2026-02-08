# CDs_and_Vinyl
category="Musical_Instruments"
tdir=test
train_file=$(ls -f CoT/cots_hidden_states_v2/train/${category}.jsonl)
eval_file=$(ls -f CoT/cots_hidden_states_v2/valid/${category}.jsonl)
test_file=$(ls -f CoT/cots_hidden_states_v2/${tdir}/${category}.jsonl)
info_file=$(ls -f data/info/${category}*.txt)
echo ${train_file} ${test_fie} ${info_file} ${eval_file}
port=$((RANDOM % 5000 + 10000))
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
array=(0 1 2 3 4 5 6 7)
task_name="latent_sl_linear_${category}"
lr=3e-4
align_weight=1.0
pda_weight=1.0
out=./output_dir_v2/${category}/latent_sl_align_lr_${lr}_data_v2_v5_step_6_infonce_pda
mkdir -p ${out}
# Replace with your actual base model path
# for example: Qwen/Qwen2.5-1.5B
# BASE_MODEL="Qwen/Qwen2.5-1.5B-Instruct"
BASE_MODEL="/mnt/tidal-sh01/usr/xiayu6/xiayu/checkpoint/Qwen_2_5_1_5B"
torchrun --nproc_per_node=8 --nnodes=1 --master_port=$port \
    src/latent_pretrain/latent_attention_train_v5.py \
    --base_model $BASE_MODEL \
    --micro_batch_size 1 \
    --batch_size 128 \
    --sample -1 \
    --step 6 \
    --align 1 \
    --align_weight $align_weight \
    --alignment_loss infonce \
    --PDA 1 \
    --PDA_weight $pda_weight \
    --num_epochs 5 \
    --learning_rate ${lr} \
    --train_file ${train_file} --eval_file ${eval_file} \
    --output_dir ${out} --category ${category} \
    > >(tee -a ${out}/${task_name}.log) 2> >(tee -a ${out}/${task_name}.err >&2)

# available gpu

# total number of gpus
nn=8
res_out=./output_dir/${category}_base/latent_sl_linear_lr_${lr}
mkdir -p ${res_out}
python src/utils/split.py --input_path $test_file \
        --output_path ${res_out} --nn ${nn}

model_ckpt=./output_dir/${category}/latent_sl/latent_sl_linear_lr_${lr}
for (( i=0; i<$nn; i++ ))
do
    export CUDA_VISIBLE_DEVICES=${array[$i]}
    echo ${category}_base/${i}.jsonl
    python src/latent_pretrain/latent_attention_eval.py --batch_size 16 \
        --base_model $model_ckpt --sample -1 \
        --info_file ${info_file} --category ${category} \
        --test_data_path ${res_out}/${i}.jsonl \
        --result_json_data ${res_out}/${i}.json &
done
wait
python src/utils/merge.py --input_path ${res_out} \
        --output_path ${model_ckpt}/final_result.json --nn ${nn}
python src/utils/calc.py --path ${model_ckpt}/final_result.json \
        --item_path ${info_file}