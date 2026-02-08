# LaRec: Unleashing LLM-based Latent Reasoning for Generative Recommendation

This repository provides the official implementation of **LaRec**, a framework designed to leverage the latent reasoning capabilities of Large Language Models (LLMs) to enhance generative recommendation performance.

---

## 🛠️ Installation

We recommend using [Conda](https://docs.conda.io/en/latest/) for environment management.

```bash
# Create and activate the environment
conda create -n LaRec python=3.10 -y
conda activate LaRec

# Install core dependencies
pip install trl==0.16.1 transformers==4.51.1 datasets accelerate fire

# Install inference and acceleration engines
pip install vllm==0.8.2 xformers

# Install high-performance attention (requires GPU support)
pip install flash-attn==2.7.3 --no-build-isolation
```

---

## ⚙️ Setup

### 1. Dataset Preparation
Download the **Amazon Product Data** from the [UCSD Amazon Dataset](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/).  
Place the files into the `datasets/` directory and extract them.

### 2. Data Processing
Preprocess the datasets using the following scripts:

* **Amazon Dataset**: 
  ```bash
  python process.py
  ```
* **MovieLens-100K**: 
  ```bash
  python process_ml.py
  ```

---

## 🧠 Phase 1: Latent Pre-training

This phase aligns the model's latent space with structured reasoning steps.

### Step 1: Construct Fine-grained Preference Dataset
1. **Reasoning Generation**: Use an LRM (e.g., **Qwen-72B** or **QwQ-32B**) with *Target-Oriented Reverse Reasoning* prompts:
   ```bash
   python batch_infer_preference.py
   ```
2. **Feature Extraction**: Extract hidden states for each reasoning step:
   ```bash
   python get_hidden_state_thread.py
   ```
3. **Data Assembly**: Construct the final step-level alignment dataset:
   ```bash
   python get_data.py
   ```

### Step 2: Training & Evaluation
* **Execute Training**:
  ```bash
  cd LaRec && bash scripts/latent_pretraining/latent_train_new_data_v2_v5_align_pda.sh
  ```
* **Run Testing**:
  ```bash
  bash scripts/latent_pretrain/latent_train_eval_data_v2_v5_instruments.sh
  ```

---

## ⚖️ Phase 2: Personalized RL-tuning

This phase applies Reinforcement Learning to fine-tune the model using personalized guidance distributions.

### Step 1: User Profile Analysis
Analyze user history to construct a personalized guidance distribution:
```bash
cd data && python impl.py
```

### Step 2: GRPO Tuning
Execute the Personalized RL-tuning phase (based on **Group Relative Policy Optimization**):
```bash
bash scripts/Personalized_RL/attention_grpo_v3_standard_pda.sh
```

### Step 3: Final Evaluation
```bash
bash scripts/Personalized_RL/attention_grpo_v3_standard_pda.sh
```
