import json
import re
from tqdm import tqdm

def extract_and_process_history_list(prompt_text):
    """
    从prompt文本中提取history_list，处理后再替换回去
    """
    # 使用正则表达式提取<Historical Interactions>和<Next Item User Likes>之间的内容
    pattern = r'<Historical Interactions>\n(.*?)\n<Next Item User Likes>'
    match = re.search(pattern, prompt_text, re.DOTALL)
    
    if not match:
        return prompt_text  # 如果没有找到匹配，返回原文本
    
    original_history_list = match.group(1).strip()
    
    # 处理history_list，提取title
    processed_history = process_history_list(original_history_list)
    
    # 替换回原文本
    updated_prompt = prompt_text.replace(original_history_list, processed_history)
    
    return updated_prompt

def process_history_list(history_list):
    """
    处理history_list，提取所有title并用分号连接
    """
    titles = []
    # 按换行符分割每个项目
    items = history_list.split('\n')
    
    for item in items:
        if item.strip():  # 确保不是空行
            # 查找title:的位置
            title_start = item.find('title:')
            if title_start != -1:
                # 查找category:的位置，确定title的结束位置
                category_start = item.find('category:')
                if category_start != -1:
                    # 提取title内容（去掉开头的'title:'）
                    title_content = item[title_start + 6:category_start].strip()
                    # 去掉可能的逗号
                    if title_content.endswith(','):
                        title_content = title_content[:-1].strip()
                    titles.append(title_content)
    
    # 用分号连接所有title
    return '; '.join(titles)

# 处理JSONL文件的完整代码
def process_jsonl_file(input_file, output_file):
    """
    处理整个JSONL文件
    """
    with open(input_file, 'r', encoding='utf-8') as infile, \
         open(output_file, 'w', encoding='utf-8') as outfile:
        
        for line_num, line in tqdm(enumerate(infile, 1)):
            if line.strip():
                try:
                    data = json.loads(line)
                    
                    # 处理prompt字段
                    if 'prompt' in data:
                        updated_prompt = extract_and_process_history_list(data['prompt'])
                        data['prompt'] = updated_prompt
                    
                    # 写入处理后的数据
                    outfile.write(json.dumps(data, ensure_ascii=False) + '\n')
                    
                except json.JSONDecodeError as e:
                    print(f"第{line_num}行JSON解析错误: {e}")

# 测试示例
def test_example():
    prompt_text = """You are a recommendation master capable of deeply analyzing user preferences based on their historical interactions. 
The following are the items the user has interacted with:
<Historical Interactions>
title:Dream Theater, category:CDs & Vinyl-Rock-Progressive-Progressive Rock
title:Homo Erraticus 5.1 Mi Media Book, category:CDs & Vinyl-Classic Rock
title:Lazaretto, category:CDs & Vinyl-Pop
<Next Item User Likes>:
{Target_item}
Please analyze the user's preferences step by step based on their historical behavior. Your analysis should align closely with the next item the user likes, but the analysis content must not include any information related to the next item the user likes.
Output requirements:
Analyze preferences step by step. Each step of the analysis must start with ###."""
    
    print("处理前:")
    print(prompt_text)
    print("\n" + "="*50 + "\n")
    
    result = extract_and_process_history_list(prompt_text)
    print("处理后:")
    print(result)

# 使用方法
if __name__ == "__main__":
    # 测试示例
    # test_example()
    
    # 处理文件
    category = 'Musical_Instruments'
    process_jsonl_file(f'/mnt/tidal-sh01/usr/xiayu6/xiayu/LaRec/CoT/cots_hidden_states/valid/{category}.jsonl', f'/mnt/tidal-sh01/usr/xiayu6/xiayu/LaRec/CoT/cots_hidden_states_v2/valid/{category}.jsonl')