import json
import os
import pandas as pd
import ast
import multiprocessing
from vllm import LLM, SamplingParams
from tqdm import tqdm
from transformers import AutoTokenizer

# --- 配置参数 ---
FILE_PATH = '/mnt/tidal-sh01/usr/xiayu6/xiayu/LaRec/data/valid/Musical_Instruments_5_2015-1-2018-11.csv'
CATEGORY_JSON_PATH = '/mnt/tidal-sh01/usr/xiayu6/xiayu/LaRec/data/info/Musical_Instruments_item_detailed_5_2015-1-2018-11.json'  # 请替换为实际路径
OUTPUT_PATH = '/mnt/tidal-sh01/usr/xiayu6/xiayu/LaRec/CoT/cots/valid/Musical_Instruments.jsonl'
MODEL_PATH = '/mnt/tidal-sh01/usr/xiayu6/xiayu/checkpoint/Qwen_2_5_72B_Instruct'
GPUS = 8
short_qwen_prompt = "You are a helpful assistant. You will provide very concise and helpful response."

def get_recommendation_prompt(history_items, next_item):
    """
    生成符合任务要求的 Prompt 模板
    """
    history_str = ""
    for item in history_items:
        history_str += f"title:{item['title']}, category:{item['category']}\n"
    
    prompt = f"""You are a recommendation master capable of deeply analyzing user preferences based on their historical interactions. 
The following are the items the user has interacted with:
<Historical Interactions>
{history_str.strip()}
<Next Item User Likes>:
title:{next_item['title']}, category:{next_item['category']}
Please analyze the user's preferences step by step based on their historical behavior. Your analysis should align closely with the next item the user likes, but the analysis content must not include any information related to the next item the user likes.
Output requirements:
Analyze preferences step by step. Each step of the analysis must start with ###.
"""
    return prompt

def load_categories(path):
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    # 将 list 转换为 '-' 连接的字符串以符合模板格式
    return {k: "-".join(v['category']) for k, v in data.items()}

def process_data():
    print("正在加载数据和类目映射...")
    df = pd.read_csv(FILE_PATH)
    cat_map = load_categories(CATEGORY_JSON_PATH)
    
    results = []
    print(f"开始处理 {len(df)} 条记录...")
    
    for index, row in df.iterrows():
        try:
            # 解析历史序列 (假设 CSV 中存的是字符串形式的列表)
            h_titles = ast.literal_eval(row['history_item_title'])
            h_asins = ast.literal_eval(row['item_asins']) # 对应 category json 的 key
            
            # 组织历史交互信息
            history_list = []
            for t, aid in zip(h_titles, h_asins):
                cat = cat_map.get(str(aid), "Unknown")
                history_list.append({"title": t, "category": cat})
            
            # 当前目标物品信息
            target_item = {
                "title": row['item_title'],
                "category": cat_map.get(str(row['item_asin']), "Unknown")
            }
            
            prompt = get_recommendation_prompt(history_list, target_item)
            
            results.append({
                "index": index,
                "user_id": row['user_id'],
                "item_title": row['item_title'],
                "prompt": prompt
            })
        except Exception as e:
            print(f"处理第 {index} 行出错: {e}")
            
    return results

def run_inference(model_path, batch, bs, thread_id):
    os.environ["CUDA_VISIBLE_DEVICES"] = f'{thread_id}'
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False, trust_remote_code=True)
    # 根据要求，这里不需要 system prompt 干扰，或者使用简单的助手定义
    sampling_params = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=1024)
    llm = LLM(model=model_path, dtype='half', gpu_memory_utilization=0.8, trust_remote_code=True)

    with open(OUTPUT_PATH, 'a', encoding='utf-8') as f:
        for i in tqdm(range(0, len(batch), bs), desc=f"GPU {thread_id}"):
            current_batch = batch[i:i+bs]
            input_texts = []
            
            for item in current_batch:
                # 使用标准的 Qwen chat 格式
                messages = [
                    {"role": "system", "content": short_qwen_prompt},
                    {"role": "user", "content": item['prompt']}
                    ]
                text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                input_texts.append(text)
            
            outputs = llm.generate(input_texts, sampling_params)
            
            for item, output in zip(current_batch, outputs):
                record = {
                    "index": item['index'],
                    "user_id": item['user_id'],
                    "item_title": item['item_title'],
                    "prompt": item['prompt'],
                    "pred": output.outputs[0].text.strip()
                }
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
                f.flush()

if __name__ == "__main__":
    # 1. 预处理数据
    all_data = process_data()
    
    # 2. 多卡并行切分
    total = len(all_data)
    batch_size_per_gpu = (total + GPUS - 1) // GPUS
    data_batches = [all_data[i:i + batch_size_per_gpu] for i in range(0, total, batch_size_per_gpu)]

    # 3. 启动进程
    processes = []
    for i in range(len(data_batches)):
        p = multiprocessing.Process(
            target=run_inference, 
            args=(MODEL_PATH, data_batches[i], 128, i) # bs调小一点防止显存抖动
        )
        processes.append(p)
        p.start()
    
    for p in processes:
        p.join()