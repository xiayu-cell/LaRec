import fire
import os
import json

def split(input_path, output_path, nn=8):
    # 读取所有JSONL数据
    data = []
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data.append(json.loads(line.strip()))
            except json.JSONDecodeError as e:
                print(f"JSON解析错误，跳过该行: {e}")
    
    # 如果需要打乱数据，取消注释下面这行
    # import random
    # random.shuffle(data)
    
    if not os.path.exists(output_path):
        os.makedirs(output_path)
    
    data_len = len(data)
    for i in range(nn):
        start = i * data_len // nn
        end = (i+1) * data_len // nn
        chunk = data[start:end]
        
        # 保存为JSONL格式
        output_file = f'{output_path}/{i}.jsonl'
        with open(output_file, 'w', encoding='utf-8') as f:
            for record in chunk:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
        
        print(f"已保存: {output_file}, 包含 {len(chunk)} 条记录")

if __name__ == '__main__':
    fire.Fire(split)