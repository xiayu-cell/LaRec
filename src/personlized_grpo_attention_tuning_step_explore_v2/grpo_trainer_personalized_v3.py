import torch
import torch.nn as nn
from trl import GRPOTrainer
from trl.trainer.grpo_trainer import selective_log_softmax
import transformers
from difflib import SequenceMatcher # 用于计算文本相似度
from LogitProcesser_step import CFEnhancedLogitsProcessor, get_hash, get_prefix_data
from transformers import  LogitsProcessorList, TemperatureLogitsWarper

class NoiseGRPORecTrainer(GRPOTrainer):
    def __init__(self, prefix_allowed_tokens_fn, data_collator,guide_manager, tokenizer, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        if data_collator is not None:
            self.data_collator = data_collator

        def data_collate_fn(batch):
            new_batch = data_collator(batch)
            return new_batch
        self.data_collator = data_collate_fn
        self.prefix_allowed_tokens_fn = prefix_allowed_tokens_fn
        self.tokenizer = tokenizer
        self.generation_config = transformers.GenerationConfig(
            max_new_tokens=self.max_completion_length,
            do_sample=True,
            # 调用父类init的时候已经有了 temperature
            temperature=self.generation_config.temperature,
            pad_token_id=self.processing_class.pad_token_id,
        )
        
        self.guide_manager = guide_manager

    def _get_per_token_logps(self, model, input_ids, inputs_embeds, attention_mask, logits_to_keep,
                                target_emb=None,prompt_end_idx=None , labels = None):
        """
        计算 Log Probabilities。
        支持传入 inputs_embeds (用于 Thought 阶段) 或 input_ids (如果全是 Token)。
        """
        # 处理 DDP 包装
        model_to_call = model.module if hasattr(model, 'module') else model

        # 调用 forward
        # 注意：这里我们传入 inputs_embeds，所以 input_ids 设为 None (或者由 model 内部处理)
        # LatentModel.forward 会处理 inputs_embeds
        outputs = model_to_call(
            input_ids=None, 
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=False, # 计算 logps 时通常不使用 cache
            output_attentions=False,
            labels = labels,
            output_hidden_states=True,
            target_emb=target_emb,
            prompt_end_idx=prompt_end_idx
        )
        
        logits = outputs.logits # (B, Seq_Len, Vocab)
        
        # 这里的逻辑通过切片对齐 logits 和 labels
        # logits[:, :-1, :] 预测的是 input_ids[:, 1:]
        logits = logits[:, :-1, :] 
        
        # 我们只关心最后 logits_to_keep 个 token (即 completion 部分)
        # input_ids 在这里必须对应 completion 部分的 token id
        # input_ids shape: (B, Completion_Len)
        
        # 切片 logits: 取最后 logits_to_keep 个
        logits = logits[:, -logits_to_keep:]
        
        logits = logits / self.temperature

        logps = selective_log_softmax(logits, input_ids)
        # 提取辅助 Loss (如果模型计算了的话)
        # LatentModel 的 forward 如果计算了 loss，通常在 outputs.loss 中
        aux_loss = outputs.loss if hasattr(outputs, "loss") else None
        return logps, aux_loss

    def _generate_and_score_completions(self, inputs):
        device = self.accelerator.device
        step = getattr(self.model.config, "step", 6)
        
        # 1. 准备 Input (Prompt)
        # 假设 inputs["input_ids"] 包含了 prompt (和潜在的 labels，我们需要切分)
        prompt_inputs = super(GRPOTrainer, self)._prepare_inputs(inputs)
        input_ids = prompt_inputs["input_ids"]
        attention_mask = prompt_inputs["attention_mask"]
        labels = prompt_inputs["labels"]
        target_emb = prompt_inputs["target_emb"]
        user_ids = prompt_inputs["user_id"]
        
        # Compute prompt length and extract completion idsprocessing_class
        prompt_end_idx = (input_ids[0] == 151665).nonzero()[0].item()
        labels_length = (labels[0] != -100).sum(dim=-1)
        # prompt_length = input_ids.size(1) - labels_length
        prompt_ids = input_ids[:, :prompt_end_idx+step]
        label_ids = input_ids[:, prompt_end_idx+step:]
        label_mask = attention_mask[:, prompt_end_idx+step:]
        prompt_mask = attention_mask[:, :prompt_end_idx+step]
        logits_to_keep = label_ids.size(1)  # we only need to compute the logits for the completion tokens

        batch_size = prompt_ids.size(0)
        G = self.num_generations
        
        
        # 3. 生成噪声 (Noise)
        hidden_size = self.model.config.hidden_size
        
        # 生成噪声 [B*G, Hidden]
        # noise = torch.randn(
        #     (batch_size, hidden_size), device=device, dtype=self.model.dtype
        # ).mul(1.5) # 你的噪声系数
        
        # # Anchor
        # noise = noise.view(batch_size//G, G, hidden_size)
        # noise[:, 0, :] = 0.0
        # noise = noise.view(batch_size, hidden_size)

        noise = self.guide_manager.get_guide_distribution(
            user_ids, 
            sigma=1.5
        ).to(device)
        
        # 4. 【第一阶段】生成 Thought Embeddings (With Noise)
        # 必须使用 no_grad，这是采样阶段
        with torch.no_grad():
            # 调用你的 generate_embs
            # input_embs 包含了 [Prompt_Embs, Generated_Thought_Embs]
            prompt_and_thought_embeds, _, _ = self.model.generate_embs(
                prompt_ids, prompt_mask, step, noise
            )
            
            # 更新 Mask: generate_embs 内部可能会处理，但返回的 embeds 长度增加了
            # 我们需要构造对应的 attention_mask
            # prompt_and_thought_embeds shape: [B*G, Prompt_Len + Step, H]
            total_len = prompt_and_thought_embeds.shape[1]
            extended_attention_mask = torch.ones(
                (batch_size, total_len), device=device, dtype=prompt_mask.dtype
            )
            # (如果 prompt 有 padding，这里需要更精细的处理，简单起见假设全是 1)
            
        # 5. 【第二阶段】生成 Text Completion
        # 使用 generate，传入 inputs_embeds
        with torch.no_grad():
            # 注意：generate 通常需要 input_ids 来确定长度，即使传了 inputs_embeds
            # 我们构造 dummy input_ids (全 0 或 pad)，长度等于 embedding 长度
            # Qwen2 可能对 inputs_embeds 的处理比较智能
            # ccc = CFEnhancedLogitsProcessor(
            #     guidance_scale=1.0,
            #     cf_logits=None,
            #     prefix_allowed_tokens_fn=self.prefix_allowed_tokens_fn,
            #     cf_dict=None,
            #     unconditional_ids=None,
            #     model=self.model,
            #     tokenizer=self.tokenizer,
            #     num_beams=1,
            #     step=step
            # )
            # logits_processor = LogitsProcessorList([TemperatureLogitsWarper(temperature=1.0), ccc])
            
            generated_output = self.model.generate(
                inputs_embeds=prompt_and_thought_embeds,
                attention_mask=extended_attention_mask,
                max_new_tokens=self.max_completion_length,
                do_sample=True,
                temperature=2.0,
                pad_token_id=self.processing_class.pad_token_id,
                # logits_processor=logits_processor,
                # 关键：告诉模型不要再管 input_ids 了，用 embeddings
            )
            
            # 6. 提取 Completion IDs
            # generate 返回的是 token IDs。
            # 这里的行为取决于模型，如果传了 inputs_embeds，
            # 某些模型返回 [generated_tokens]，某些返回 [input_dummy_ids, generated_tokens]
            # 通常 transformers generate 返回完整的序列。
            # 但因为输入是 embeddings，无法“返回”输入的 ID。
            # 所以 generated_output 通常只包含 **新生成的 Token IDs** (如果 input_ids 未提供)
            # 或者我们需要检查 output 的长度。
            
            # 假设 generated_output 包含 [Completion IDs] (因为输入是 embeds)
            # 即使包含前面的 dummy，我们也只需要截取后半部分
            # 此时最稳妥的方法是看长度
            if generated_output.shape[1] > self.max_completion_length:
                 completion_ids = generated_output[:, -self.max_completion_length:]
            else:
                 completion_ids = generated_output

            real_label_len = label_ids.size(1)
            # completion_ids = completion_ids[:,:real_label_len]
            batch_size = completion_ids.size(0)
            m = label_ids.size(1)
            n = completion_ids.size(1)
    
            if n >= m:
                # 如果 completion_ids 已经比 label_ids 长，可以截断
                completion_ids = completion_ids[:, :m]
            else:
                # 填充到长度 m
                # 使用特定的填充 token（如 0、-100、pad_token_id 等）
                pad_token_id = 151643  # 根据实际情况调整
                padding = torch.full((batch_size, m - n), 
                           pad_token_id, 
                           dtype=completion_ids.dtype,
                           device=completion_ids.device)
                completion_ids =  torch.cat([completion_ids, padding], dim=1)

            # 去除 Pad Token (构建 Mask)
            completion_mask = (completion_ids != self.processing_class.pad_token_id).long()
            
        completion_ids = completion_ids.view(batch_size//G, G,real_label_len)
        label_ids_shape = label_ids.view(batch_size//G, G,real_label_len)
        completion_ids[:, 0] = label_ids_shape[:,0]
        completion_ids = completion_ids.view(batch_size, -1)
        # 7. 计算 Old Logprobs (策略梯度分母)
        # 我们需要针对 "Prompt+Thought" -> "Completion" 计算概率
        # 此时 inputs 是 prompt_and_thought_embeds + completion_embeds
        with torch.no_grad():
            completion_embeds = self.model.model.embed_tokens(completion_ids)
            full_embeds = torch.cat([prompt_and_thought_embeds, completion_embeds], dim=1)
            full_mask = torch.cat([extended_attention_mask, completion_mask], dim=1)
            
            logits_to_keep = completion_ids.size(1)
            
            # 调用自定义的 logps 计算，只针对 Completion 部分
            old_per_token_logps, old_aux_loss = self._get_per_token_logps(
                self.model, completion_ids, full_embeds, full_mask, logits_to_keep
            )

            # 计算 Reference Logprobs (KL)
            if self.beta == 0.0:
                ref_per_token_logps = None
            else:
                ref_per_token_logps, ref_aux_loss = self._get_per_token_logps(
                    self.ref_model, completion_ids, full_embeds, full_mask, logits_to_keep
                )

        # 8. 解码并计算 Reward
        completions_text = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        # 这里的 prompts_text 可能有点难拿，因为输入是 embedding。
        # 如果需要传给 reward function，可以用原始 input_ids decode
        label_texts = self.processing_class.batch_decode(label_ids, skip_special_tokens=True)
        
        rewards = []
        for i, pred_text, label_text in zip(range(len(completions_text)),completions_text, label_texts):
            p = pred_text.strip().lower()
            l = label_text.strip().lower()
            
            # A. 正确性奖励
            em_score = 1.0 if p == l else 0.0
            # B. 相似性奖励
            sim_score = SequenceMatcher(None, p, l).ratio()
            
            # ppl = -(-old_per_token_logps[i].clone().sum(dim=-1)/logits_to_keep).exp().to(torch.float32)
            rewards.append(em_score + sim_score)
        
        rewards = torch.tensor(rewards, device=self.accelerator.device)

        # 9. 计算 Advantages (同之前逻辑)
        rewards = rewards.view(-1, G)
        mean_rewards = rewards.mean(dim=1, keepdim=True)
        std_rewards = rewards.std(dim=1, keepdim=True)
        advantages = (rewards - mean_rewards) / (std_rewards + 1e-4)
        advantages = advantages.flatten()

        return {
            "prompt_ids": prompt_ids,             # 原始 Prompt IDs
            "completion_ids": completion_ids,     # 生成的 Text IDs
            "completion_mask": completion_mask,   
            "noise": noise,                       # 关键：保存生成时用的噪声
            "old_per_token_logps": old_per_token_logps,
            "ref_per_token_logps": ref_per_token_logps,
            "advantages": advantages,
            "prompt_mask": prompt_mask,
            "target_emb": target_emb,
            "labels": labels
        }

    def compute_loss(self, model, inputs, return_outputs=False,num_items_in_batch=None):
        if return_outputs:
            raise ValueError("GRPOTrainer does not support returning outputs")

        # 1. 解包数据
        prompt_ids = inputs["prompt_ids"]
        prompt_mask = inputs["prompt_mask"]
        completion_ids = inputs["completion_ids"]
        completion_mask = inputs["completion_mask"]
        noise = inputs["noise"] # 取出采样时的噪声
        target_emb = inputs.get("target_emb")
        label_ids = inputs.get("labels")
        
        step = getattr(self.model.config, "step", 6)

        # 2. 【重构计算图】重新生成 Thought Embeddings
        # 这一次是在 Training Loop 中，所以梯度会开启
        # 重要的是：使用相同的 noise，且 input_ids 和 prompt_mask 都是一样的
        prompt_and_thought_embeds, _, prompt_end_idx = self.model.generate_embs(
            prompt_ids, prompt_mask, step, noise
        )
        
        # 3. 拼接 Completion Embeddings
        # Completion 部分是已知的 Token，直接 Embed 即可
        # 注意：这里我们不需要 mask 掉 completion 的 embedding，因为它是 Teacher Forcing 的输入
        completion_embeds = self.model.model.embed_tokens(completion_ids)
        
        # 4. 构建完整的输入 Embeddings
        full_embeds = torch.cat([prompt_and_thought_embeds, completion_embeds], dim=1)
        
        # 构建 Full Mask
        # Thought 部分的 mask 应该是 1
        thought_len = prompt_and_thought_embeds.size(1)
        # 这里要注意 prompt_mask 的长度。假设 generate_embs 返回的是 (Prompt+Thought)
        # 我们需要构造对应长度的 mask
        B = prompt_ids.size(0)
        thought_mask = torch.ones((B, step), device=prompt_ids.device, dtype=prompt_mask.dtype)
        # 如果 generate_embs 返回的 prompt_and_thought_embeds 包含 prompt，则 mask 也要包含 prompt_mask
        # generate_embs 的实现显示它返回了 input_embs (prompt) + thought_embs (如果 cat 了的话)
        # 根据你提供的 LatentModel 代码，generate_embs 返回的是 input_embs (prompt 位置被填入) 
        # 所以它的长度应该等于 prompt_len + thought_len (如果 prompt_ids 预留了位置) 或者自动增长
        
        # 假设 generate_embs 返回的长度是 L_prefix
        L_prefix = prompt_and_thought_embeds.size(1)
        prefix_mask = torch.ones((B, L_prefix), device=prompt_ids.device) # 简化处理
        
        full_mask = torch.cat([prefix_mask, completion_mask], dim=1)

        # 5. 计算 Current Logprobs (New Policy)
        logits_to_keep = completion_ids.size(1)
        
        # 调用同样的 logps 计算函数，梯度会回传到 prompt_and_thought_embeds，进而回传到 LatentModel
        per_token_logps, aux_loss = self._get_per_token_logps(
            model, completion_ids, full_embeds, full_mask, logits_to_keep,
            target_emb=target_emb,
            prompt_end_idx = prompt_end_idx,
            labels = label_ids
        )

        # 6. 计算 GRPO Loss (PPO Clip)
        advantages = inputs["advantages"]
        old_per_token_logps = inputs["old_per_token_logps"].detach()

        # 计算 Ratio
        # ratio = exp(new_logp - old_logp)
        # 因为 new_logp 是带有梯度的，old_logp 是 detach 的，所以梯度存在
        coef_1 = torch.exp(per_token_logps - old_per_token_logps)
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)
        
        per_token_loss1 = coef_1 * advantages.unsqueeze(1)
        per_token_loss2 = coef_2 * advantages.unsqueeze(1)
        
        # PPO Loss
        per_token_loss = -torch.min(per_token_loss1, per_token_loss2)
        
        # 加入 KL (Optional)
        if self.beta != 0.0:
             ref_per_token_logps = inputs["ref_per_token_logps"]
             per_token_kl = torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1
             per_token_loss = per_token_loss + self.beta * per_token_kl

        # Mask 掉 Pad 部分
        loss = (per_token_loss * completion_mask).sum() / completion_mask.sum()

        # if aux_loss is not None:
        #     # 确保 aux_loss 是标量
        #     if aux_loss.dim() > 0:
        #         aux_loss = aux_loss.mean()
            
        #     # 你可以在这里加一个权重，例如 0.1 * aux_loss
        #     # 但通常 LatentModel 内部已经加权了 (PDA_weight)
        #     loss += aux_loss
        
        return loss