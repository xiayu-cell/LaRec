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
out=./output_dir/${category}/latent_sl_no_align_lr_${lr}
mkdir -p ${out}

# Replace with your actual base model path
# for example: Qwen/Qwen2.5-1.5B
# BASE_MODEL="Qwen/Qwen2.5-1.5B-Instruct"
BASE_MODEL="/mnt/tidal-sh01/usr/xiayu6/xiayu/checkpoint/Qwen_2_5_1_5B"
# torchrun --nproc_per_node=4 --nnodes=1 --master_port=$port \
#     src/latent_sl/latent_attention_train.py \
#     --base_model $BASE_MODEL \
#     --num_epochs 3 \
#     --learning_rate ${lr} \
#     --train_file ${train_file} --eval_file ${eval_file} \
#     --output_dir ${out} --category ${category} --sample -1 \
#     > >(tee -a ${out}/${task_name}.log) 2> >(tee -a ${out}/${task_name}.err >&2)

# available gpu

# total number of gpus
# model_ckpt=/mnt/tidal-sh01/usr/xiayu6/xiayu/E2Rec/output_dir_grpo_v2/Musical_Instruments/nomul_attn_lr_1e-5_standard_grpo_kv_cache_reward_explore_step_6_v2_add_gt_pda_twice/checkpoint-3117
# model_ckpt=/mnt/tidal-sh01/usr/xiayu6/xiayu/E2Rec/output_dir_grpo_v2/Musical_Instruments/nomul_attn_lr_1e-5_standard_grpo_kv_cache_reward_explore_step_6_v2_add_gt_pda/checkpoint-3000
# model_ckpt=/mnt/tidal-sh01/usr/xiayu6/xiayu/E2Rec/output_dir_grpo_v2/Musical_Instruments/nomul_attn_lr_1e-5_standard_grpo_kv_cache_reward_explore_step_6_v2_add_gt_pda_twice_mu_2_0/checkpoint-3117
# model_ckpt=/mnt/tidal-sh01/usr/xiayu6/xiayu/LaRec/output_dir_v2/Musical_Instruments/latent_sl_align_lr_3e-4_data_v2_v5_step_6_infonce_pda_pda_weight_1_0/checkpoint-2080
model_ckpt=/mnt/tidal-sh01/usr/xiayu6/xiayu/LaRec/output_dir_grpo_v2/Musical_Instruments/nomul_attn_lr_1e-5_standard_grpo_kv_cache_reward_explore_step_6_v2_add_gt_pd_origin/checkpoint-3117

echo ${model_ckpt}

nn=8
res_out=./output_dir/${category}_base/latent_sl_no_algin_linear_lr_${lr}
mkdir -p ${res_out}
python src/utils/split.py --input_path $test_file \
        --output_path ${res_out} --nn ${nn}

for (( i=0; i<$nn; i++ ))
do
    export CUDA_VISIBLE_DEVICES=${array[$i]}
    echo ${category}_base/${i}.jsonl
    python src/latent_pretrain/latent_attention_eval_v5.py \
        --batch_size 16 \
        --base_model $model_ckpt \
        --sample -1 \
        --step 6 \
        --info_file ${info_file} --category ${category} \
        --test_data_path ${res_out}/${i}.jsonl \
        --result_json_data ${res_out}/${i}.json &
done
wait
python src/utils/merge.py --input_path ${res_out} \
        --output_path ${model_ckpt}/final_result.json --nn ${nn}
python src/utils/calc.py --path ${model_ckpt}/final_result.json \
        --item_path ${info_file}