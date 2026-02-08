import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union
from transformers import Qwen2ForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
import json
# 改动：
# 和 latentR3格式一样，只是修改了generate_embs()

class VanillaRoPE(nn.Module):
    def __init__(self, hidden_size, device=None):
        super(VanillaRoPE, self).__init__()
        base = 1000
        dim = hidden_size
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).float().to(device) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()
        device_type = x.device.type
        device_type = device_type if isinstance(device_type, str) and device_type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

class SelfAttentionLayer(torch.nn.Module):
    def __init__(self, hidden_size, end_k = -1):
        super().__init__()
        self.hidden_size = hidden_size
        self.end_k = end_k
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.scale_score = 1.0/(self.hidden_size ** 0.5)
        self.rope = VanillaRoPE(hidden_size)

    @staticmethod
    def mask_to_weights(attention_mask, thought_id_idx, end_k=-1):
        # if thought_id_idx is not None:
        #     raise ValueError("attention_mask must have the same size as thought_id_idx")
        # if end_k != -1:
        #     for i in range(attention_mask.size(0)):
        #         idx = thought_id_idx[i].item()
        #         start_idx = max(0, idx - end_k)
        #         attention_mask[i].zero_()
        #         attention_mask[i, start_idx:idx] = 1
        # else:
            # for i in range(attention_mask.size(0)):
            #     idx = thought_id_idx[i].item()
        attention_mask[:, thought_id_idx:] = 0
        attention_weight = torch.zeros_like(attention_mask, dtype=torch.float32)
        attention_weight = attention_weight.masked_fill(~attention_mask.bool(), float('-inf'))
        return attention_weight

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor,
                thought_id_idx) -> torch.Tensor:
        attention_mask = SelfAttentionLayer.mask_to_weights(attention_mask.clone(), thought_id_idx, self.end_k)
        cos, sin = self.rope(
            hidden_states,
            position_ids=torch.arange(0, hidden_states.shape[1], device=hidden_states.device).unsqueeze(0)
        )
        batch_size, seq_len, _ = hidden_states.shape
        Q = self.query(hidden_states)
        K = self.key(hidden_states)
        V = self.value(hidden_states)
        Q, K = apply_rotary_pos_emb(Q, K, cos.squeeze(0), sin.squeeze(0), unsqueeze_dim=0)
        if thought_id_idx is None:
            indices = torch.full((batch_size,), seq_len - 1, device=hidden_states.device)
        else:
            indices = thought_id_idx - 1
            if (indices < 0) or (indices > seq_len):
                raise ValueError(f"{thought_id_idx-1} exceeds valid sequence {seq_len} indices")
        Q_selected = Q[torch.arange(batch_size), indices].unsqueeze(1)
        attn_scores = torch.matmul(Q_selected, K.transpose(-2, -1)) * self.scale_score
        attn_scores += attention_mask.unsqueeze(1)
        attn_weights = F.softmax(attn_scores, dim=-1)
        output_selected = torch.matmul(attn_weights, V)
        output = output_selected.squeeze(1)
        return output

class Noise(nn.Module):
    def __init__(self, hidden_size):
        super(Noise, self).__init__()
        self.mu = nn.Linear(hidden_size, hidden_size, bias=False)
        self.log_var = torch.nn.Parameter(torch.tensor([float('-10')] * hidden_size))

    def forward(self, x):
        x = self.mu(x)
        std = torch.exp(self.log_var / 2)
        return x + torch.randn_like(x).mul(std)

class LatentModel(Qwen2ForCausalLM):
    def __init__(self, config):
        super().__init__(config)
        # 投影层：将 Hidden State 映射为 Latent Embedding
        self.linear = nn.Linear(config.hidden_size, config.hidden_size)
        self.attention = SelfAttentionLayer(config.hidden_size, end_k=getattr(config, "end_k", -1))
        # 如果你的 thought token 还没有加入 config，建议在这里硬编码或从外部传入
        # 这里假设 config.vocab_size - 1 是 <|Thought|>，或者你需要外部指定
        self.thought_token_id = 151665
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        num_logits_to_keep: int = 0,
        # --- 自定义参数 ---
        explicit_step_states: Optional[torch.Tensor] = None, # [B, Steps, H]
        target_emb: Optional[torch.Tensor] = None, # [B, H]
        teacher_forcing_ratio: float = 0.0, # 0.0=全自回归, 1.0=全Teacher,
        prompt_end_idx = None,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        
        # 1. 配置参数
        steps = getattr(self.config, "step", 0)
        latent_mode = getattr(self.config, "latent_mode", "causal")
        align = getattr(self.config, "align", 0)
        loss = getattr(self.config, "alignment_loss", 'mse')
        PDA = getattr(self.config, "PDA", 0)
        PDA_weight = getattr(self.config, "PDA_weight", 1)
        # print("end_k", getattr(self.config, "end_k", -1))
        
        # if self.training is False:
        #     print("evaluate")
        if steps != 0 and input_ids is not None and inputs_embeds is None and input_ids.size() == attention_mask.size():
            inputs_embeds,thought_embs,prompt_end_idx = self.generate_embs(input_ids, attention_mask, steps)
            input_ids = None
        # elif input_ids is not None and inputs_embeds is None and input_ids.size()!=attention_mask.size():
            # 这个时候是在做生成任务，已经有了cache所以用input_ids即可
        output =  super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=True,
            return_dict=return_dict,
            cache_position=cache_position,
            num_logits_to_keep=num_logits_to_keep,
            **kwargs,
        )

        if target_emb is not None and prompt_end_idx is not None:
            print("写入。。。。")
            # ce_loss = output.loss
            # total_loss = ce_loss
            PDA_lossfn = ProgressiveDirectionAlignmentLoss()
            hidden_state = output['hidden_states'][-1]
            # prompt_end_idx = (input_ids[0] == self.thought_token_id).nonzero()[0].item()
            thought_embs = hidden_state[:,prompt_end_idx-1:prompt_end_idx-1+steps,:]
            PDA_loss = PDA_lossfn(thought_embs, target_emb)

            # with open('/mnt/tidal-sh01/usr/xiayu6/xiayu/E2Rec/visualization/supervision.jsonl', 'a') as f:
            #     record = {
            #         'latent_states': thought_embs.cpu().tolist(),
            #         'target_state': target_emb.cpu().tolist()
            #     }
            #     f.write(json.dumps(record, ensure_ascii=False) + '\n')
            #     f.flush()
                
            
            # align_weight = getattr(self.config, "align_weight", 0.1)
            # if align == 1:
            #     total_loss = align_weight * alignment_loss
            total_loss = torch.tensor(0.0, device=self.device)
            if PDA == 1:
                total_loss = PDA_weight * PDA_loss
            output.loss = total_loss

        return output

    # =================================================================
    # 高效推理方法 (KV-Cache Support)
    # =================================================================
    # def generate_embs(self, input_ids, attention_mask, step):
    #     """
    #     用于 inference 阶段，自动替换 input_ids 中的 thought 占位符为生成的 embeddings
    #     """
    #     input_embs = self.model.embed_tokens(input_ids)
    #     if step == 0:
    #         return input_embs, None,None
    #     output_mid = super().forward(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
    #     # 取第一行的第一个 thought 索引
    #     prompt_end_idx = (input_ids[0] == self.thought_token_id).nonzero()[0].item()
    #     thought_first_idx = prompt_end_idx
    #     # 1. 识别 Prompt 部分 (去掉末尾的占位符)
    #     # 假设 input_ids 是 [Prompt, Thought_Placeholders]
    #     # 简单做法：直接切片
    #     # prompt_len = prompt_end_idx
    #     # prompt_ids = input_ids[:, :prompt_len]
    #     # prompt_mask = attention_mask[:, :prompt_len]

    #     hidden_states = output_mid['hidden_states']
    #     batch_size, seq_len, _ = hidden_states[-1].shape
    #     generated_emb = []
    #     # 2. Prompt Forward (Get KV Cache)
    #     # with torch.no_grad():
    #     #     prompt_embeds = self.model.embed_tokens(prompt_ids)
    #     #     outputs = super().forward(
    #     #         inputs_embeds=prompt_embeds,
    #     #         attention_mask=prompt_mask,
    #     #         use_cache=True,
    #     #         output_hidden_states=True
    #     #     )
        
    #     # past_key_values = outputs.past_key_values
    #     # last_hidden = outputs.hidden_states[-1][:, -1, :]
        
    #     # generated_embs = []
    #     # current_mask = prompt_mask
    #     # curr_input_state = last_hidden
        
    #     # 3. Autoregressive Latent Generation
    #     for t in range(step):
    #         if prompt_end_idx is None:
    #             # 取每个样本的最后一个位置（seq_len - 1）
    #             indices = torch.full((batch_size,), seq_len - 1, device=hidden_states.device)
    #         else:
    #             indices = prompt_end_idx - 1
    #             if (indices < 0) or (indices >= seq_len):
    #                 raise ValueError("thought_id_idx-1 exceeds valid sequence indices")
    #         # 生成 Embedding
    #         # Q_selected = hidden_states[-1][torch.arange(batch_size), indices]
    #         # generated_emb.append(Q_selected.unsqueeze(1))
    #         # input_embs[:, prompt_end_idx] = self.linear(Q_selected)
    #         input_embs[:, prompt_end_idx] = self.attention(
    #             hidden_states=hidden_states[-1], attention_mask=attention_mask,
    #             thought_id_idx=prompt_end_idx,
    #         ).to(input_embs.dtype)
            
    #         if t == step - 1:
    #             # last_thought_embedding = next_input
    #             break
    #         # 单步 Forward 更新 KV Cache
    #         step_out = super().forward(
    #             inputs_embeds=input_embs,
    #             attention_mask=attention_mask,
    #             output_hidden_states=True,
    #         )

    #         hidden_states = step_out['hidden_states']
    #         prompt_end_idx +=1
        
    #     if len(generated_emb) > 0:
    #         thought_embs = torch.cat(generated_emb,dim=1)
    #     else:
    #         thought_embs = None
    #     return input_embs,thought_embs,thought_first_idx

    import torch

    def generate_embs(self, input_ids, attention_mask, step):
        """
        优化版 inference：使用 KV Cache 避免重复计算，极大降低显存和耗时。
        """
        # 0. 开启 inference 模式 (如果不需要梯度回传，必须加这个，省下大量显存)
        # 如果这个函数是在 torch.no_grad() 上下文中调用的，这一行可以省略
        # with torch.no_grad(): 
    
        # 1. 初始化 Embedding
        input_embs = self.model.embed_tokens(input_ids)
    
        if step == 0:
            return input_embs, None, None

        # 2. 定位 Thought 开始的位置
        # 假设 batch 内所有样本的 thought 起始位置对齐，或者取第一个样本做参考
        # 注意：为了 KV Cache 对齐，建议 batch 内的 prompt 长度通过 padding 对齐
        prompt_end_idx = (input_ids[0] == self.thought_token_id).nonzero()[0].item()
        thought_first_idx = prompt_end_idx

        # 3. Prefill 阶段：只计算 Prompt 部分 (不包含后面的占位符)
        # 输入: [Prompt_Tokens]
        prompt_embs = input_embs[:, :prompt_end_idx, :]
        prompt_mask = attention_mask[:, :prompt_end_idx]

        outputs = super().forward(
            inputs_embeds=prompt_embs,
            attention_mask=prompt_mask,
            use_cache=True,  # 关键：开启 KV Cache
            output_hidden_states=True
        )

        past_key_values = outputs.past_key_values
        # 获取最后一个 token 的 hidden state，用于生成第一个 thought
        hidden_states = outputs.hidden_states[-1]
    
        generated_emb_list = []

        # 4. Autoregressive Loop (逐步生成)
        for t in range(step):
            # --- A. 生成当前步的 Thought Embedding ---
            # 注意：这里假设 self.attention 只需要当前的 hidden state 即可生成
            # 如果 self.attention 需要回顾全文 hidden states，KV Cache 模式下需要特殊处理（通常 inference 不需要）
            # 调用你的生成逻辑
            # 注意：attention_mask 在这里主要用于 self.attention 内部逻辑
            # 如果 self.attention 需要全长的 mask，需要动态构建，但在 embedding 生成通常只看当前状态
            new_thought_emb = self.attention(
                hidden_states=hidden_states, 
                attention_mask=prompt_mask, # Inference生成时通常只需当前隐向量，如果需要 mask 需额外处理
                thought_id_idx=prompt_end_idx + t 
            ).to(input_embs.dtype)
        
            # 存入 input_embs (用于最终返回)
            # 注意：input_embs 是全长的，我们需要填入正确的位置

            input_embs[:, prompt_end_idx + t, :] = new_thought_emb
            generated_emb_list.append(new_thought_emb.unsqueeze(1))
        
            if t == step - 1:
                break

            # --- B. 单步 Forward 更新 KV Cache ---
            # 只输入刚生成的这一个 Embedding
            next_input_embeds = new_thought_emb.unsqueeze(1) # Shape: (Batch, 1, Dim)
        
            # 动态更新 Mask: 
            # Cache 模式下，attention_mask 需要包含 past + current。
            # HuggingFace 模型通常会自动处理 mask 的拼接，或者我们可以只传当前的 mask (全是1)
            # 简单起见，传 None 让模型根据 input 长度自动推导，或者构造一个 (Batch, 1) 的 mask
            step_mask = torch.ones((input_ids.shape[0], 1), device=input_ids.device, dtype=attention_mask.dtype)
            prompt_mask = torch.cat([prompt_mask,step_mask],dim=1)
            step_out = super().forward(
                inputs_embeds=next_input_embeds,
                # 注意：某些模型要求这里的 mask 是全长的（past_length + 1），
                # 但大多标准 HF 模型在使用 past_key_values 时，mask 只需要对应 inputs_embeds 的长度
                attention_mask=step_mask, 
                past_key_values=past_key_values, # 传入上一部的 Cache
                use_cache=True,
                output_hidden_states=True
            )

            # 更新状态
            past_key_values = step_out.past_key_values
            hidden_states = torch.cat([hidden_states,step_out.hidden_states[-1]],dim=1) # Shape: (Batch, 1, Dim)

        # 5. 整理输出
        if len(generated_emb_list) > 0:
            thought_embs = torch.cat(generated_emb_list, dim=1)
        else:
            thought_embs = None
        
        
        return input_embs, thought_embs, thought_first_idx
    
    def contrastive_alignment_loss(self, student_emb, teacher_emb, temp=0.07):
        """
        student_emb: [B, Steps, H]
        teacher_emb: [B, Steps, H]
        """
        B, S, H = student_emb.shape
    
        # 1. 归一化 (必须!)
        student_norm = F.normalize(student_emb, dim=-1)
        teacher_norm = F.normalize(teacher_emb, dim=-1)
    
        # 2. 变形: 我们把 Steps 维度合入 Batch 维度，或者独立处理
        # 策略 A: 严格对齐 Step (推荐)。Step 1 只和 Step 1 对比。
        # 这样能学到 Step 1 特有的 "Category" 属性，Step 6 特有的 "Item" 属性
    
        total_loss = 0
        for t in range(S):
            s_t = student_norm[:, t, :] # [B, H]
            t_t = teacher_norm[:, t, :] # [B, H]
        
            # 计算相似度矩阵 [B, B]
            # logits[i, j] 表示 student_i_t 与 teacher_j_t 的相似度
            logits = torch.matmul(s_t, t_t.T) / temp
        
            # 目标: 对角线是正样本 (i, i)
            labels = torch.arange(B, device=student_emb.device)
        
            total_loss += F.cross_entropy(logits, labels)
        
        return total_loss / S

    def Distillation_kl(self, student_emb, teacher_emb):
        # 假设 model.lm_head 是可用的
        # 注意：这需要显存较大，因为要计算 vocab_size 的 logits

        # 1. 计算 Student Logits
        student_logits = self.lm_head(student_emb) # [B, Steps, Vocab]

        # 2. 计算 Teacher Logits (不传导梯度)
        with torch.no_grad():
            teacher_logits = self.lm_head(teacher_emb.to(student_emb.dtype))

        # 3. KL Divergence Loss
        # log_target=True 因为我们传入的是 log_softmax (Soft Labels)
        loss_fct = nn.KLDivLoss(reduction="batchmean", log_target=True)

        s_log_probs = F.log_softmax(student_logits, dim=-1)
        t_log_probs = F.log_softmax(teacher_logits, dim=-1)

        alignment_loss = loss_fct(s_log_probs, t_log_probs)
        
        return alignment_loss

class ProgressiveDirectionAlignmentLoss(nn.Module):
    """
    递进式“方向”对齐损失 (Progressive Direction Alignment Loss)
    
    目标:
    迫使 LLM 的每一步隐式推理（Latent Step）都朝着最终的目标答案（Target Item）前进。
    解决推理过程中的“空转”或“路径不一致”问题。
    """
    def __init__(self, reduction='mean', eps=1e-8):
        super(ProgressiveDirectionAlignmentLoss, self).__init__()
        self.reduction = reduction
        self.eps = eps

    def forward(self, thought_embs, target_emb):
        """
        计算方向对齐损失。
        
        Args:
            thought_embs (torch.Tensor): 隐式推理状态序列。
                                         Shape: (Batch_Size, Steps, Hidden_Size)
                                         z_1, z_2, ..., z_K
            target_emb (torch.Tensor): 目标Item的Embedding。
                                       Shape: (Batch_Size, Hidden_Size)
                                       e_{T+1}
        
        Returns:
            torch.Tensor: 计算出的 loss 值。
        """
        # 1. 准备数据
        # 我们需要计算相邻两步之间的变化，所以 steps 维度必须 > 1
        B, S, H = thought_embs.shape
        if S < 2:
            # 如果只有一步推理，无法计算“方向变化”，返回 0 损失
            return torch.tensor(0.0, device=thought_embs.device, requires_grad=True)

        # current_states: z_k (从第 1 步到倒数第 2 步)
        # Shape: (B, S-1, H)
        current_states = thought_embs[:, :-1, :]
        
        # next_states: z_{k+1} (从第 2 步到最后一步)
        # Shape: (B, S-1, H)
        next_states = thought_embs[:, 1:, :]

        # 2. 计算“实际推理方向” (Actual Direction)
        # t_k = z_{k+1} - z_k
        # Shape: (B, S-1, H)
        actual_directions = next_states - current_states

        # 3. 计算“理想推理方向” (Ideal Direction)
        # d_k = e_{T+1} - z_k
        # 我们希望 z_k 下一步能直接走向 target
        # Shape: (B, 1, H) -> (B, S-1, H)
        target_expanded = target_emb.unsqueeze(1).expand(-1, S-1, -1)
        ideal_directions = target_expanded

        # 4. 计算余弦相似度 (Cosine Similarity)
        # 我们希望 actual 和 ideal 的方向尽可能一致 (cos_sim -> 1)
        # Cosine Similarity 输出范围 [-1, 1]
        # Shape: (B, S-1)
        cos_sim = F.cosine_similarity(actual_directions, ideal_directions, dim=-1, eps=self.eps)

        # 5. 构建 Loss
        # Loss = 1 - CosineSimilarity
        # 当方向完全一致时，cos_sim = 1, Loss = 0
        # 当方向相反时，cos_sim = -1, Loss = 2
        loss_per_step = 1.0 - cos_sim

        # 6. 聚合 Loss (Reduction)
        if self.reduction == 'mean':
            return loss_per_step.mean()
        elif self.reduction == 'sum':
            return loss_per_step.sum()
        else:
            return loss_per_step