## LaRec: Unleashing LLM-based Latent Reasoning for Generative Recommendation

## Install
conda create -n LaRec python=3.10

pip install trl==0.16.1 transformers==4.51.1 datasets accelerate fire
 
pip install vllm==0.8.2 xformers
 
pip install flash-attn==2.7.3 --no-build-isolation

## Setup

1. Download dataset
   You can download the Amazon dataset from: https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/, place it in the corresponding folder under datasets and extract it.
   
2. Data Processing
    (1) For the Amazon dataset, run:
        python process.py
    (2) For MovieLens-100K, run:
        python process_ml.py
   
## For Latent Pre-training
1. Construct Fine-grained Preference Dataset
    (1) Use an LRM (e.g., Qwen-72B/QwQ-32B) and construct Target-Oriented Reverse Reasoning prompts to generate preferences.
        python  batch_infer_preference.py
    (2) Obtain the hidden states for each preference step:
        python get_hidden_state_thread.py
    (3) Construct the Step-level Alignment dataset:
        python get_data.py
2. Execute training for the Latent Pretraining phase:
    cd LaRec & bash scripts/latent_pretraining/latent_train_new_data_v2_v5_align_pda.sh

3. Testing:
    bash scripts/latent_pretrain/latent_train_eval_data_v2_v5_instruments.sh

## For Personalized RL-tuning
1. Analyze user history to construct a personalized guidance distribution:
    cd data & python impl.py
2. Execute Personalized RL-tuning:
    bash scripts/Personalized_RL/attention_grpo_v3_standard_pda.sh
3. Testing:
    bash scripts/Personalized_RL/attention_grpo_v3_standard_pda.sh

