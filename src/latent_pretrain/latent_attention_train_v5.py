import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)
import fire
import torch
import pandas as pd
import transformers
from transformers import (
    AutoTokenizer,
    EarlyStoppingCallback,
    DataCollatorForSeq2Seq,
)
from LatentSupervisionCollator_v2 import LatentCollator
from layers_ar_v5 import LatentModel
from reasoning_dataset_v2 import LatentRDataset
# torch.backends.cuda.enable_cudnn_sdp(False)
import logging
from datasets import concatenate_datasets
os.environ["TOKENIZERS_PARALLELISM"] = "false"

def create_dataset_safely(data, batch_size=1000):
    datasets = []
    for i in range(0, len(data), batch_size):
        batch = data[i:i+batch_size]
        # batch_dataset = HFDataset.from_list(batch)
        batch_dataset = HFDataset.from_dict({k: [v[k] for v in batch] for k in batch[0].keys()})
        datasets.append(batch_dataset)
    
    return concatenate_datasets(datasets)

def train(
    # model/data params
    base_model: str = "/mnt/tidal-sh01/usr/xiayu6/xiayu/checkpoint/Qwen_2_5_1_5B",  # the only required argument
    train_file: str="/mnt/tidal-sh01/usr/xiayu6/xiayu/E2Rec/CoT/cots_hidden_states_test/train/CDs_and_Vinyl.jsonl",
    eval_file: str="/mnt/tidal-sh01/usr/xiayu6/xiayu/E2Rec/CoT/cots_hidden_states_test/valid/CDs_and_Vinyl.jsonl",
    output_dir: str = "./output_test/",
    sample: int = -1,
    seed: int = 0,
    # attention hyper parameters
    end_k: int = -1,
    # training hyperparams
    batch_size: int = 128,
    micro_batch_size: int = 4,
    num_epochs: int = 3,
    learning_rate: float = 3e-4,
    cutoff_len: int = 512,
    # llm hyperparams
    train_on_inputs: bool = True,  # if False, masks out inputs in loss
    group_by_length: bool = False,  # faster, but produces an odd training loss curve
    resume_from_checkpoint: str = None,  # either training checkpoint or final adapter
    local_rank: int = 0,
    deepspeed: str ="./deepspeed.json",
    category: str="CDs_and_Vinyl",
    K: int = 0,
    # --- 核心：Latent Reasoning 参数 ---
    latent_mode: str = "causal", # "causal" (K>0) 或 "sft" (K=0)
    kl_weight: float = 0.1,
    contrastive_weight: float = 1.0,
    contrastive_temp: float = 0.07,
    step: int = 6,
    align: int=1,
    align_weight: float = 0.1,
    alignment_loss: str='mse',
    PDA: int=0,
    PDA_weight: float = 1.0
):
    category_dict = {"movielens_v2": "movie","movielens": "movie","Office_Products": "office products", "Books": "books", "steam": "games", "CDs_and_Vinyl": "musics", "Toys_and_Games": "toys and games", "Video_Games": "video games", "Musical_Instruments": "music instruments", "Sports_and_Outdoors": "sports and outdoors", "Pet_Supplies": "pet supplies", "Arts_Crafts_and_Sewing": "arts products", "Movies": "movie", "yelp": "resturant"}
    print(category)
    print(learning_rate)
    print("step: ", step)
    print("sample: ", sample)
    print("alignment_loss: ", alignment_loss)
    print("align_weight: ", align_weight)
    print("PDA: ", PDA)
    print("PDA_weight: ", PDA_weight)

    category = category_dict[category]
    assert (
        base_model
    )
    gradient_accumulation_steps = batch_size // micro_batch_size
    device_map = "auto"
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world_size != 1
    if ddp:
        device_map = {"": int(os.environ.get("LOCAL_RANK") or 0)}
        gradient_accumulation_steps = gradient_accumulation_steps // world_size
    model = LatentModel.from_pretrained(
        base_model,
        # load_in_8bit=True,
        torch_dtype=torch.bfloat16,
        # device_map=device_map,
    )
    model.attention.end_k = end_k
    model.config.loss_type = "ce"
    ##############################################################################
    ##################                                 
    ##################   add a special token here to represent latent thought
    ##################
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    additional_special_tokens = tokenizer.additional_special_tokens
    print("Additional special tokens:", tokenizer.additional_special_tokens)
    additional_special_tokens.append("<|Thought|>")
    num_added_toks = tokenizer.add_special_tokens({"additional_special_tokens": additional_special_tokens})
    print("We have added", num_added_toks, "tokens")
    print("Additional special tokens:", tokenizer.additional_special_tokens)
    model.resize_token_embeddings(len(tokenizer))
    assert tokenizer("<|Thought|>")['input_ids'][0] == len(tokenizer) - 1
    ##################
    ##############################################################################
    thought_token = "<|Thought|>"
    if latent_mode == "causal":
        logging.info(f"Latent mode 'causal' (K>0) detected. Adding special token: {thought_token}")
    else:
        logging.info("Latent mode 'sft' (K=0) detected. No special token needed.")

    # 设置 config
    model.config.latent_mode = latent_mode
    model.config.step = step
    model.config.kl_weight = kl_weight
    model.config.contrastive_weight = contrastive_weight
    model.config.contrastive_temp = contrastive_temp
    model.config.align = align
    model.config.align_weight = align_weight
    model.config.alignment_loss = alignment_loss
    model.config.PDA = PDA
    model.config.PDA_weight = PDA_weight

    logging.info(f"Model config set to: latent_mode='{latent_mode}'")
    ##############################################################################
    train_data = LatentRDataset(train_file=train_file, model=model, tokenizer=tokenizer, max_len=cutoff_len,  sample=sample, seed=seed, category=category, K = K,step = step)
    val_data = LatentRDataset(train_file=eval_file, model=model,tokenizer=tokenizer, max_len=cutoff_len,  sample=min(sample, 5000), category=category, K = K,step = step)
    print("LOAD DATA FINISHED")
    logging.info(f"Datasets loaded. Train: {len(train_data)}, Val: {len(val_data)}")

    ##############################################################################
    # 实例化 Collator 
    data_collator = LatentCollator(
            tokenizer=tokenizer,
            max_len=cutoff_len,
            model_hidden_size=model.config.hidden_size # 传入 hidden_size
        )
    ##############################################################################


    if resume_from_checkpoint:
        # Check the available weights and load them
        checkpoint_name = os.path.join(
            resume_from_checkpoint, "pytorch_model.bin"
        )  # Full checkpoint
    if not ddp and torch.cuda.device_count() > 1:
        model.is_parallelizable = True
        model.model_parallel = True
    from datasets import Dataset as HFDataset
    print("train_data 0 keys:", train_data[0].keys())

    try:
        hf_train_dataset = HFDataset.from_dict({k: [v[k] for v in train_data] for k in train_data[0].keys()})
        print("Successfully created dataset using from_list")
    except Exception as e:
        print(f"from_list failed: {e}")
        # 如果失败，尝试分批处理
        hf_train_dataset = create_dataset_safely(train_data, batch_size=500)
    # hf_train_dataset = HFDataset.from_dict({k: [v[k] for v in train_data] for k in train_data[0].keys()})
    try:
        hf_val_dataset = HFDataset.from_dict({k: [v[k] for v in val_data] for k in val_data[0].keys()})
        print("Successfully created dataset using from_list")
    except Exception as e:
        print(f"from_list failed: {e}")
        # 如果失败，尝试分批处理
        hf_val_dataset = create_dataset_safely(val_data, batch_size=500)
    # hf_val_dataset = HFDataset.from_dict({k: [v[k] for v in val_data] for k in val_data[0].keys()})

    trainer = transformers.Trainer(
        # deepspeed=deepspeed,
        model=model,
        train_dataset=hf_train_dataset,
        eval_dataset=hf_val_dataset,
        processing_class=tokenizer,
        args=transformers.TrainingArguments(
            # deepspeed=deepspeed,
            per_device_train_batch_size=micro_batch_size,
            per_device_eval_batch_size=micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=100,
            num_train_epochs=num_epochs,
            learning_rate=learning_rate,
            bf16=True,
            logging_steps=1,
            optim="adamw_torch",
            lr_scheduler_type="cosine",
            eval_strategy="epoch",
            save_strategy="epoch",
            output_dir=output_dir,
            save_total_limit=5,
            load_best_model_at_end=True,
            ddp_find_unused_parameters=True if ddp else None,
            group_by_length=group_by_length,
            report_to="none",
            remove_unused_columns=False
        ),
        data_collator=data_collator,
        callbacks = [EarlyStoppingCallback(early_stopping_patience=2)],
    )
    model.config.use_cache = False
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

if __name__ == "__main__":
    fire.Fire(train)