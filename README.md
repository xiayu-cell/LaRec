## LaRec: Unleashing LLM-based Latent Reasoning for Generative Recommendation

## Install
conda create -n LaRec python=3.10

pip install trl==0.16.1 transformers==4.51.1 datasets accelerate fire
 
pip install vllm==0.8.2 xformers
 
pip install flash-attn==2.7.3 --no-build-isolation

## Setup

1. Download dataset
   你可以到这里下载Amazon数据集：https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/，将放到datasets对应的文件夹下面并解压缩。
   
2. 数据处理
    (1) 对于Amazon数据集，运行：
        python process.py
    (2) 对于MovieLens-100K，运行：
        python process_ml.py
   
## For Latent Pre-training
1. 构建细粒度偏好数据集
    (1) 使用LRM，比如Qwen-72B/QwQ-32B等，构造Target-Oriented Reverse Reasoning 提示词进行偏好生成。
        python  batch_infer_preference.py
    (2) 获取每个偏好步骤的hidden state：
        python get_hidden_state_thread.py
    (3) 构造 Step-level Alignment 数据集
        python get_data.py
2. 执行 Latent Pretraining 阶段的训练：
    cd LaRec & bash scripts/latent_pretraining/latent_train_new_data_v2_v5_align_pda.sh

3. 测试：
    bash scripts/latent_pretrain/latent_train_eval_data_v2_v5_instruments.sh

## For Personalized RL-tuning
1. 统计用户历史，用于构造个性化引导分布：
    cd data & python impl.py
2. 执行Personalized RL-tuning：
    bash scripts/Personalized_RL/attention_grpo_v3_standard_pda.sh
3. 测试：
    bash scripts/Personalized_RL/attention_grpo_v3_standard_pda.sh

