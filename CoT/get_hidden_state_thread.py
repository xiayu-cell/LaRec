import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import re
import os
import multiprocessing
from tqdm import tqdm

# ---------------------------------------------------------------------------
# 1. 配置
# ---------------------------------------------------------------------------

# ！！重要！！
# 替换为你生成 'pred' 时所使用的 Qwen 模型的路径或 HF 名称
MODEL_NAME_OR_PATH = "/mnt/tidal-sh01/usr/xiayu6/xiayu/checkpoint/Qwen_2_5_1_5B"

# 你的输入和输出文件
INPUT_JSONL = "/mnt/tidal-sh01/usr/xiayu6/xiayu/LaRec/CoT/cots/valid/Musical_Instruments.jsonl"
OUTPUT_JSONL = "/mnt/tidal-sh01/usr/xiayu6/xiayu/LaRec/CoT/cots_hidden_states/valid/Musical_Instruments.jsonl"

# GPU配置 - 使用多个GPU
GPU_IDS = [0,1,2, 3, 4,5,6,7]  # 根据你的GPU情况调整
BATCH_SIZE_PER_PROCESS = 4  # 每个进程的批处理大小

# ---------------------------------------------------------------------------
# 2. 数据处理函数
# ---------------------------------------------------------------------------

def load_and_preprocess_data(input_file):
    """加载并预处理数据"""
    print(f"Loading data from {input_file}...")
    dataset = load_dataset('json', data_files=input_file, split='train')
    
    processed_data = []
    for example in dataset:
        prompt = example.get('prompt', '')
        prompt = prompt.split('<Next Item User Likes>')[0]
        prompt = prompt + 'Please analyze the user\'s preferences step by step based on their historical behavior, and recommend the next item of interest to the user.'
        prompt = prompt + '### Response:'
        pred = example.get('pred', '')
        
        processed_data.append({
            'original_data': example,
            'prompt': prompt,
            'pred': pred
        })
    
    print(f"Loaded {len(processed_data)} examples")
    return processed_data

def split_data_for_processes(data, num_processes):
    """将数据分割给多个进程"""
    total_size = len(data)
    batch_size = total_size // num_processes
    
    batches = []
    for i in range(num_processes):
        start_idx = i * batch_size
        if i == num_processes - 1:
            # 最后一个进程处理剩余的所有数据
            end_idx = total_size
        else:
            end_idx = start_idx + batch_size
        batches.append(data[start_idx:end_idx])
    
    return batches

# ---------------------------------------------------------------------------
# 3. 单个进程的处理函数
# ---------------------------------------------------------------------------

def process_batch(process_id, gpu_id, data_batch, output_file, model_path):
    """单个进程的处理函数"""
    # 设置当前进程使用的GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    
    print(f"Process {process_id} starting on GPU {gpu_id} with {len(data_batch)} examples")
    
    # 加载模型和分词器
    device = torch.device("cuda")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    model.eval()
    
    def get_step_hidden_states(prompt, pred):
        """获取步骤的隐藏状态"""
        step_texts = re.split(r'(?=###)', pred)
        step_texts = [s.strip() for s in step_texts if s.strip()]
        
        step_hidden_states = []
        
        if not step_texts:
            return []

        cumulative_text = prompt
        
        with torch.no_grad():
            for step_text in step_texts:
                text_to_process = cumulative_text + "\n" + step_text
                
                inputs = tokenizer(text_to_process, return_tensors="pt")
                inputs = {k: v.to(device) for k, v in inputs.items()}

                outputs = model(**inputs, output_hidden_states=True)
                last_hidden_states = outputs.hidden_states[-1]
                last_token_hidden_state = last_hidden_states[0, -1, :]
                
                step_hidden_states.append(last_token_hidden_state.cpu().tolist())
                cumulative_text = text_to_process

        return step_hidden_states
    
    # 处理当前批次的数据
    results = []
    for i, item in enumerate(tqdm(data_batch, desc=f"Process {process_id}")):
        try:
            prompt = item['prompt']
            pred = item['pred']
            original_data = item['original_data']
            
            hidden_states_list = get_step_hidden_states(prompt, pred)
            
            output_data = original_data.copy()
            output_data['step_hidden_states'] = hidden_states_list
            output_data['num_steps_found'] = len(hidden_states_list)
            output_data['process_id'] = process_id
            output_data['gpu_id'] = gpu_id
            
            results.append(output_data)
            
        except Exception as e:
            print(f"Process {process_id} error at item {i}: {e}")
            # 出错时保存原始数据但不包含隐藏状态
            output_data = original_data.copy()
            output_data['step_hidden_states'] = []
            output_data['num_steps_found'] = 0
            output_data['process_id'] = process_id
            output_data['gpu_id'] = gpu_id
            output_data['error'] = str(e)
            results.append(output_data)
    
    # 写入结果到文件（使用文件锁确保线程安全）

    with open(output_file, 'a', encoding='utf-8') as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')
    
    print(f"Process {process_id} completed, processed {len(results)} examples")
    
    # 清理GPU内存
    del model
    torch.cuda.empty_cache()

# ---------------------------------------------------------------------------
# 4. 主程序
# ---------------------------------------------------------------------------

def main():
    print("Starting multi-process hidden state extraction...")
    
    # 检查输入文件
    if not os.path.exists(INPUT_JSONL):
        print(f"Error: Input file not found at {INPUT_JSONL}")
        return
    
    # 创建输出目录（如果不存在）
    output_dir = os.path.dirname(OUTPUT_JSONL)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    # 清空或创建输出文件
    open(OUTPUT_JSONL, 'w', encoding='utf-8').close()
    
    # 加载和预处理数据
    all_data = load_and_preprocess_data(INPUT_JSONL)
    
    # 确定进程数量（基于可用的GPU数量）
    num_processes = min(len(GPU_IDS), len(all_data))
    print(f"Using {num_processes} processes on GPUs: {GPU_IDS[:num_processes]}")
    
    # 分割数据
    data_batches = split_data_for_processes(all_data, num_processes)
    
    # 创建并启动进程
    processes = []
    for i in range(num_processes):
        gpu_id = GPU_IDS[i]
        data_batch = data_batches[i]
        
        p = multiprocessing.Process(
            target=process_batch,
            args=(i, gpu_id, data_batch, OUTPUT_JSONL, MODEL_NAME_OR_PATH)
        )
        processes.append(p)
        p.start()
    
    # 等待所有进程完成
    for p in processes:
        p.join()
    
    print(f"All processes completed. Output saved to {OUTPUT_JSONL}")
    
    # 验证输出
    final_dataset = load_dataset('json', data_files=OUTPUT_JSONL, split='train')
    print(f"Final output contains {len(final_dataset)} examples")

if __name__ == "__main__":
    # 设置多进程启动方法
    multiprocessing.set_start_method('spawn', force=True)
    main()