# category="CDs_and_Vinyl"

for category in "Musical_Instruments"; do

    tdir=test
    train_file=$(ls -f CoT/cots_hidden_states_v2/train/${category}.jsonl)
    eval_file=$(ls -f CoT/cots_hidden_states_v2/valid/${category}.jsonl)
    test_file=$(ls -f CoT/cots_hidden_states_v2/${tdir}/${category}.jsonl)
    impl_file=$(ls -f data/impl/${category}.csv)
    info_file=$(ls -f data/info/${category}*.txt)
    echo ${train_file} ${test_fie} ${info_file} ${eval_file} ${impl_file}
    for lr in 1e-5 5e-4 5e-5; do
        export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        task_name=nomul_attn_lr_${lr}
        base_model=/mnt/tidal-sh01/usr/xiayu6/xiayu/LaRec/output_dir_v2/Musical_Instruments/latent_sl_align_lr_3e-4_data_v2_v5_step_6_infonce_pda/checkpoint-1557
        out=./output_dir_grpo_v2/${category}/${task_name}_standard_grpo_kv_cache_reward_explore_step_6_v2_add_gt_wo_pda
        mkdir -p $out
        torchrun --nnodes=1 --nproc_per_node=8 --master_port=$((RANDOM % 9999 + 10000)) \
            src/personlized_grpo_attention_tuning_step_explore_v2/train_noise_grpo_personalized_v3.py --category $category \
            --num_generations 4 --sample -1 --num_epochs 3 --info_file $info_file \
            --impl_file $impl_file \
            --step 6 \
            --base_model $base_model --output_dir $out --beta 0.00 \
            --sample -1 \
            --mu 1.0 \
            --batch_size 256 --micro_batch_size 8 --lr $lr --seed 42 \
            --train_file $train_file --eval_file $eval_file \
            --num_iterations 1 --epsilon 0.2 --epsilon_high 0.28 \
            > >(tee -a ${out}/${task_name}.log) 2> >(tee -a ${out}/${task_name}.err >&2)
        
    done

done