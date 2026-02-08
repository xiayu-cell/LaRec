import json
import random
import multiprocessing
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
from typing import List
import numpy as np
import pandas as pd
import ast

class Tokenizer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.bos_id: int = self.tokenizer.bos_token_id
        self.eos_id: int = self.tokenizer.eos_token_id

    def encode(self, s: str, bos: bool, eos: bool) -> List[int]:
        if not isinstance(s, str):
            s = str(s) # 简单的容错
        t = self.tokenizer.encode(s)
        # 移除可能自动添加的 bos/eos 以便手动控制
        if self.bos_id is not None:
            while len(t) > 0 and t[0] == self.bos_id:
                t = t[1:]
        if self.eos_id is not None:
            while len(t) > 0 and t[-1] == self.eos_id:
                t = t[:-1]
        
        if bos and self.bos_id is not None:
            t = [self.bos_id] + t
        if eos and self.eos_id is not None:
            t = t + [self.eos_id]
        return t

    def decode(self, t: List[int]) -> str:
        return self.tokenizer.decode(t)

class LatentRDataset(Dataset):
    def __init__(self, train_file, model, tokenizer, max_len=2048, sample=-1, test=False, seed=0, category="", K=4, dedup=False, step=6, guide_manager=None):
        self.data = []
        with open(train_file, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    self.data.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print(f"JSON 解析错误: {e}, 行内容: {line}")
        
        # df = pd.read_csv(impl_path)
        # result_dict = {}

        # for _, row in df.iterrows():
        #     user_id = row['user_id']
    
        #     # 对每个需要转换的列进行处理
        #     value_dict = {
        #     'history_title_list': ast.literal_eval(row['history_title_list']),
        #     'history_id_list': ast.literal_eval(row['history_id_list']),
        #     'history_item_time': ast.literal_eval(row['history_item_time']),
        #     'history_num': row['history_num']  # 如果history_num是数值类型，不需要转换
        # }
    
        #     # 如果history_num也是字符串格式的列表，也进行转换
        #     if isinstance(row['history_num'], str):
        #         value_dict['history_num'] = ast.literal_eval(row['history_num'])
    
        #     result_dict[user_id] = value_dict

        # self.history_dict = result_dict
        self.model = model
        self.tokenizer = Tokenizer(tokenizer)
        # 获取 thought token ID (假设已添加进 tokenizer)
        encoded_thought = self.tokenizer.encode("<|Thought|>", bos=False, eos=False)
        # 兼容 encode 返回 list 的情况
        self.thought_token_id = encoded_thought[0] if isinstance(encoded_thought, list) else encoded_thought

        self.test = test
        self.max_len = max_len
        self.category = category
        self.K = K
        self.dedup = dedup
        self.step = step
        self.guide_manager = guide_manager
        
        random.seed(seed)
        if sample > 0:
            self.data = random.sample(self.data, sample)
        # 初始化数据
        self.get_inputs() 
        # self.get_inputs_mp()

    def __len__(self):
        return len(self.data)

    def get_history(self, example):
        prompt = example.get('prompt')
        prompt = prompt.split('<Next Item User Likes>')[0]
        prompt = prompt + f'Please recommend a new {self.category} that the user may bought.'
        prompt = prompt + '### Response: \n'
        target_item = example.get('item_title')
        return {"input": prompt, "output": target_item}
    
    def pre(self, example):
        # ---------------------------------------------------------
        # 1. 构建 Prompt (保留你的原始逻辑)
        # ---------------------------------------------------------
        prompt = example.get('prompt')
        prompt = prompt.split('<Next Item User Likes>')[0]
        prompt = prompt + f'Please recommend a new {self.category} that the user may bought.'
        prompt = prompt + '### Response: \n'
        
        instruction = prompt
        # Prompt 通常需要 BOS，不需要 EOS
        prompt_ids = self.tokenizer.encode(instruction, bos=True, eos=False)
        
        # ---------------------------------------------------------
        # 3. 构建 Thought Tokens (仅生成 list，不拼接)
        # ---------------------------------------------------------
        thought_ids = [self.thought_token_id] * self.step
        
        # if self.test:
        #     return {
        #          "prompt_ids": prompt_ids,
        #         "thought_ids": thought_ids,
        #     }
        # ---------------------------------------------------------
        # 4. 构建 Label/Target Tokens (仅生成 list，不拼接)
        # ---------------------------------------------------------
        target_item = example.get('item_title')
        # Label 不需要 BOS，需要 EOS
        label_ids = self.tokenizer.encode(target_item, bos=False, eos=True)
        
        pure_label_ids = torch.tensor(label_ids[:-1],dtype=torch.long)
        # 获取 embedding 层
        embedding_layer = self.model.get_input_embeddings()
        # 获取 label tokens 的 embeddings
        label_embeddings = embedding_layer(pure_label_ids)  # [seq_len, hidden_size]
        target_emb = torch.mean(label_embeddings, dim=0)
        # ---------------------------------------------------------
        # 5. 返回未拼接的字典 (关键修改点)
        # ---------------------------------------------------------
        # 我们不再这里计算 input_ids = prompt + thought + label
        # 而是分别返回，让 Collator 决定怎么 Pad
        if self.step == 0:
            return {
            "prompt_ids": prompt_ids,
            "label_ids": label_ids,
            }
        
        user_id = example.get('user_id')

        return {
            "user_id": self.guide_manager.convert_user_ids_to_tensor(user_id), 
            "prompt_ids": prompt_ids,
            "thought_ids": thought_ids,
            "label_ids": label_ids,
            # "history_item_token_ids": self.history_dict[user_id], 
            "target_emb": target_emb
        }
    
    def get_inputs(self):
        inputs = []
        for i in tqdm(range(len(self.data))):
            example = self.data[i]
            inputs.append(self.pre(example))
            # print(inputs[-1])
        # print(inputs[:10])
        self.inputs = inputs
    
    # def get_inputs_mp(self):
    #     with multiprocessing.Pool(processes=multiprocessing.cpu_count()) as pool:
    #         inputs = list(tqdm(pool.imap(self.pre, range(len(self.data)//2)), total=len(self.data)))
        
    #     self.inputs = inputs

    def get_inputs_mp(self):
        """使用多进程处理数据的正确版本"""
        with multiprocessing.Pool(processes=multiprocessing.cpu_count()) as pool:
            inputs = list(tqdm(
                pool.imap(self.pre, self.data),  # 直接传递 example 数据
                total=len(self.data)
            ))
    
        self.inputs = inputs

    def get_all(self):
        temp = []
        for i in range(len(self.data)):
            temp.append(self.get_history(self.data[i]))
        return temp
    
    def get_inputs_list(self):
        return self.inputs

    def __getitem__(self, idx):
        return self.inputs[idx]