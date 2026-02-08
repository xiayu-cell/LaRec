import torch
from dataclasses import dataclass
from typing import Any, Dict, List
import numpy as np

@dataclass
class LatentCollator:
    tokenizer: Any
    max_len: int = 2048
    model_hidden_size: int = 4096
    
    def __post_init__(self):
        # 获取 pad_token_id
        if hasattr(self.tokenizer, "tokenizer"): 
            self.pad_token_id = self.tokenizer.tokenizer.pad_token_id or self.tokenizer.tokenizer.eos_token_id
        else:
            self.pad_token_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
            
        # 记录原始 padding side，防止副作用
        self.original_padding_side = self.tokenizer.padding_side

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        # 1. 快速分离数据 (List comprehension 很快)
        # 构造 tokenizer.pad 需要的格式: [{'input_ids': ...}, {'input_ids': ...}]
        thoughts = None
        states_list = None
        target_emb = None
        prompts = [{"input_ids": f["prompt_ids"], "attention_mask": [1]*len(f["prompt_ids"])} for f in features]
        if "thought_ids" in features[0]:
            thoughts = [{"input_ids": f["thought_ids"], "attention_mask": [1]*len(f["thought_ids"])} for f in features]
        labels = [{"input_ids": f["label_ids"], "attention_mask": [1]*len(f["label_ids"])} for f in features]
        
        if "explicit_step_states" in features[0]:
            states_list = [f["explicit_step_states"] for f in features]

        if "target_emb" in features[0]:
            target_emb = torch.tensor([f["target_emb"] for f in features])  

        if "user_id" in features[0]:
            user_id = torch.tensor([f["user_id"] for f in features])  


        # 2. 批量 Padding (调用 Rust 底层，极快)
        
        # --- A. Prompt 左填充 ---
        self.tokenizer.padding_side = "left"
        # return_tensors="pt" 直接返回 Tensor，省去转换开销
        prompt_batch = self.tokenizer.pad(prompts, return_tensors="pt", padding="longest")
        
        # --- B. Label 右填充 ---
        self.tokenizer.padding_side = "right"
        label_batch = self.tokenizer.pad(labels, return_tensors="pt", padding="longest")
        
        # --- C. Thought 右填充 (虽然通常定长，但为了保险) ---
        if thoughts is not None:
            thought_batch = self.tokenizer.pad(thoughts, return_tensors="pt", padding="longest")
        else:
            thought_batch = None

        # 3. 拼接 Tensor (Vectorized Operation)
        # 此时我们有三个独立的 Tensor Block，直接拼接
        
        # input_ids: [Pad_Prompt | Thought | Label_Pad]
        if thought_batch is not None:
            input_ids = torch.cat([
                prompt_batch["input_ids"], 
                thought_batch["input_ids"], 
                label_batch["input_ids"]
            ], dim=1)

            # attention_mask: [0_Prompt | 1_Thought | 1_Label]
            # 注意：tokenizer.pad 自动生成的 mask 对 pad 是 0，对内容是 1，这正是我们要的
            attention_mask = torch.cat([
            prompt_batch["attention_mask"], 
            thought_batch["attention_mask"], 
            label_batch["attention_mask"]
        ], dim=1)

            ignore_len = prompt_batch["input_ids"].shape[1] + thought_batch["input_ids"].shape[1]

        else:
            input_ids = torch.cat([
                prompt_batch["input_ids"], 
                label_batch["input_ids"]
            ], dim=1)
            
            attention_mask = torch.cat([
                prompt_batch["attention_mask"], 
                label_batch["attention_mask"]
            ], dim=1)

            ignore_len = prompt_batch["input_ids"].shape[1]
   
        # 4. 构建 Labels (用于 Loss 计算)
        # 只有 Label 部分需要计算 Loss，Prompt 和 Thought 部分设为 -100
        
        # 创建 Prompt+Thought 部分的 Ignore Mask
        # shape: [B, Len_Prompt + Len_Thought]
        ignore_labels = torch.full((len(features), ignore_len), -100, dtype=torch.long)
        
        # 处理 Label 部分：把 Pad Token 替换为 -100
        # label_batch["input_ids"] 包含了 Pad Token ID
        real_label_ids = label_batch["input_ids"].clone() # Clone 一份修改
        # 使用 masked_fill 快速替换
        # 注意：我们要基于 attention_mask 来判断哪里是 Pad，因为 pad_token_id 可能和 eos 一样
        real_label_ids.masked_fill_(label_batch["attention_mask"] == 0, -100)
        
        # 拼接 Labels
        final_labels = torch.cat([ignore_labels, real_label_ids], dim=1)
        
        # 5. 截断 (Handle Max Length)
        # 如果超长，从左边截断 (丢弃 Prompt 的 Pad 或 内容)
        if input_ids.shape[1] > self.max_len:
            input_ids = input_ids[:, -self.max_len:]
            attention_mask = attention_mask[:, -self.max_len:]
            final_labels = final_labels[:, -self.max_len:]
            
        if states_list is None:
            return {
                "user_id": user_id,
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": final_labels,
                "target_emb":target_emb
            }
        # 6. 处理 States (Numpy -> Tensor 堆叠)
        # 由于我们在 Dataset 已经转为 Numpy，这里 stack 比较快
        # 需要处理 shape 不一致的情况 (如果 Dataset 没处理好)
        
        # 如果 Dataset 保证了 shape 一致 (step, hidden)，直接 stack
        try:
            # np.stack 比 torch.stack 处理 list of arrays 通常更快
            states_np = np.stack(states_list) 
            explicit_step_states = torch.from_numpy(states_np)
        except ValueError:
            # Fallback: 如果 shape 不齐，手动 Pad (比较慢，应尽量避免)
            max_step = thought_batch["input_ids"].shape[1]
            padded_states = []
            for s in states_list:
                s_tensor = torch.tensor(s) if not isinstance(s, torch.Tensor) else s
                if s_tensor.shape[0] < max_step:
                    pad = torch.zeros((max_step - s_tensor.shape[0], self.model_hidden_size))
                    s_tensor = torch.cat([s_tensor, pad])
                padded_states.append(s_tensor[:max_step])
            explicit_step_states = torch.stack(padded_states)

        # if target_emb is not None:
        #     target_emb = torch.cat(target_emb,dim=0)
        # 7. 恢复 tokenizer 设置 (良好的编程习惯)
        # 虽然 padding_side 可以在下次调用时覆盖，但最好复原
        # self.tokenizer.padding_side = self.original_padding_side 
        # (实际上为了性能，只要保证每次调用都显式设置 padding_side，不恢复也行)
        return {
            "user_id": user_id,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": final_labels,
            "explicit_step_states": explicit_step_states,
            "target_emb":target_emb
        }