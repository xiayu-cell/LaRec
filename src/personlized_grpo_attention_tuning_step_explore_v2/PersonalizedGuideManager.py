import pandas as pd
import numpy as np
import torch
import ast
from tqdm import tqdm

class PersonalizedGuideManager:
    def __init__(self, csv_path, model, tokenizer,max_length=128):
        """
        :param csv_path: 数据路径
        :param model: 你的 Transformer 模型 (需包含 get_input_embeddings 方法)
        :param tokenizer: 配套的 Tokenizer
        :param max_length: 文本截断长度
        """
        self.csv_path = csv_path
        self.model = model
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # --- 新增：ID 映射字典 ---
        self.user_str_to_int = {} # {'AVCQ...': 0, 'B001...': 1}
        self.user_int_to_str = {} # {0: 'AVCQ...', 1: 'B001...'}

        # 1. 存储用户历史 (User ID -> List of Titles)
        self.user_history_map = {}
        # 2. 存储 Item 对应的向量缓存 (Title -> Embedding Tensor)
        self.item_embedding_cache = {}
        
        # 初始化：加载数据并预计算 Embedding
        self._initialize_system()

    def _initialize_system(self):
        print(">>> Loading Data and Pre-computing Embeddings...")
        df = pd.read_csv(self.csv_path)

        # 1. 构建 User ID 映射
        unique_users = df['user_id'].unique()
        print(f">>> Found {len(unique_users)} unique users.")
        
        for idx, user_str in enumerate(unique_users):
            self.user_str_to_int[user_str] = idx
            self.user_int_to_str[idx] = user_str
        
        all_unique_titles = set()
        
        # --- 第一步：解析 CSV 并收集所有唯一的 Title ---
        for _, row in tqdm(df.iterrows(), total=df.shape[0], desc="Parsing History"):
            user_id = row['user_id']
            user_int = self.user_str_to_int[user_id] # 转换 String -> Int
            # 解析字符串列表 "['Title A', 'Title B']"
            try:
                history_list = ast.literal_eval(row['history_title_list'])
                if not isinstance(history_list, list): continue
                
                # 保存用户历史
                if len(history_list) > 0:
                    self.user_history_map[user_int] = history_list
                    # 收集 Title 用于去重计算
                    for title in history_list:
                        all_unique_titles.add(title)
            except Exception as e:
                pass # 忽略解析错误的行

        # --- 第二步：批量计算 Embedding (避免重复计算) ---
        unique_titles_list = list(all_unique_titles)
        print(f">>> Found {len(unique_titles_list)} unique items. Computing embeddings...")
        
        batch_size = 64 # 根据显存调整
        self.model.eval() # 确保评估模式
        
        # 获取 Embedding Layer (通常是一个 nn.Embedding)
        # 注意：这里我们只用 Embedding 层，不需要过整个 Transformer
        embedding_layer = self.model.get_input_embeddings()

        with torch.no_grad():
            for i in tqdm(range(0, len(unique_titles_list), batch_size), desc="Encoding Items"):
                batch_titles = unique_titles_list[i : i + batch_size]
                
                # Tokenize
                inputs = self.tokenizer(
                    batch_titles, 
                    return_tensors="pt", 
                    padding=True, 
                    truncation=True, 
                    max_length=self.max_length
                )
                
                input_ids = inputs['input_ids']     # [batch, seq_len]
                attention_mask = inputs['attention_mask'] # [batch, seq_len]
                
                # 获取 Token Embeddings: [batch, seq_len, hidden_dim]
                token_embeddings = embedding_layer(input_ids)
                
                # --- 核心：计算 Mean (考虑 Mask，排除 padding 的影响) ---
                # 扩展 mask 维度以匹配 embedding: [batch, seq_len, 1]
                mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
                
                # Sum(embeddings * mask) / Sum(mask)
                sum_embeddings = torch.sum(token_embeddings * mask_expanded, 1)
                sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
                
                mean_embeddings = sum_embeddings / sum_mask # [batch, hidden_dim]
                
                # 存入 Cache
                for title, emb in zip(batch_titles, mean_embeddings):
                    # 转移到 CPU 节省显存，采样时再放回 GPU，或者一直留在 GPU 视显存而定
                    self.item_embedding_cache[title] = emb

        print(">>> Initialization Complete.")

    # --- 新增工具方法：将原始 User List 转换为 Tensor ---
    def convert_user_ids_to_tensor(self, str):
        """
        helper function: 把 ['AVCQ...', 'B001...'] 转换成 tensor([0, 1])
        """
        int_id= self.user_str_to_int[str]
        return int_id

    def get_guide_distribution(self, user_ids, sigma=0.1):
        """
        在 RL Rollout 阶段调用此函数
        :param user_ids: list or tensor of user_ids
        :param sigma: 噪声标准差
        :return: Tensor [batch_size, hidden_dim]
        """
        guides = []
        if isinstance(user_ids, torch.Tensor):
            user_ids = user_ids.tolist()
            
        for uid in user_ids:
            history = self.user_history_map.get(uid)
            
            if history:
                # 1. 均匀混合：随机选一个锚点 Title
                anchor_title = np.random.choice(history)
                # 2. 查表获取 Embedding
                anchor_emb = self.item_embedding_cache.get(anchor_title)
                
                # 容错：如果缓存里没有（极少见），用零向量代替
                if anchor_emb is None:
                    anchor_emb = torch.zeros(self.model.config.hidden_size)
            else:
                # 冷启动用户/无历史用户的处理
                anchor_emb = torch.zeros(self.model.config.hidden_size)
            
            guides.append(anchor_emb)
            
        guide_tensor = torch.stack(guides)
        
        # 3. 注入高斯噪声: H_0 = e + N(0, sigma)
        noise = torch.randn_like(guide_tensor) * sigma
        final_guide = guide_tensor + noise
        
        return final_guide