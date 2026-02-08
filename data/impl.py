import pandas as pd
import ast
from collections import Counter

def process_history_and_popular_items(input_file, history_output_file, popular_output_file):
    print(f"1. 正在读取文件: {input_file}")
    df = pd.read_csv(input_file)

    # --- 准备工作 ---
    final_user_data = [] # 用于存储处理后的用户历史
    global_item_counter = Counter() # 全局计数器，用于统计热门 Item
    item_id_to_title = {} # 辅助字典，用于最后保存热门 Item 的 Title

    # 按 user_id 分组
    print("2. 正在聚合用户历史并统计 Item 热度...")
    grouped = df.groupby('user_id')

    for user_id, group in grouped:
        # --- A. 收集单个用户的所有交互 ---
        interactions = []

        def add_interaction(i_title,i_time,i_id):
            interactions.append((i_title,i_time, i_id))

        def parse_and_add_history(row):
            try:
                h_ids = ast.literal_eval(row['history_item_id'])
                h_titles = ast.literal_eval(row['history_item_title'])
                h_times = ast.literal_eval(row['history_timestamp'])
                
                if not isinstance(h_ids, list): h_ids = []
                if not isinstance(h_titles, list): h_titles = []
                if not isinstance(h_times, list): h_times = []

                for t, i, title in zip(h_times, h_ids, h_titles):
                    interactions.append((title,t ,i))
            except Exception:
                pass

        # 1. 遍历该用户的所有行 (Target Item)
        for _, row in group.iterrows():
            add_interaction(row['item_title'], row['timestamp'], row['item_id'])

        # 2. 补充最早和最晚的 History (防止滑动窗口遗漏)
        if not group.empty:
            first_row = group.sort_values('timestamp').iloc[0]
            parse_and_add_history(first_row)
            
            last_row = group.sort_values('timestamp').iloc[-1]
            parse_and_add_history(last_row)

        # --- B. 去重 (Deduplication) ---
        # 此时 interactions 包含 (timestamp, item_id, item_title)
        # 必须去重，否则同一个用户的同一次交互会被统计多次，导致热门计算错误
        # unique_interactions = list(set(interactions))
        unique_interactions = interactions


        # --- C. 排序 (按时间戳) ---
        unique_interactions.sort(key=lambda x: x[1])

        # --- D. 拆分数据并更新全局计数 ---
        if unique_interactions:
            sorted_times = [x[1] for x in unique_interactions]
            sorted_ids = [x[2] for x in unique_interactions]
            sorted_titles = [x[0] for x in unique_interactions]
            count = len(sorted_ids)
            
            # 【关键步骤】更新全局热门计数器
            # 我们只统计去重后的数据，即：每个用户对某个物品只贡献1次热度（UV逻辑）
            # 如果你想统计PV（点击次数），请在去重前统计
            global_item_counter.update(sorted_ids)
            
            # 更新 ID 到 Title 的映射 (为了最后输出好看)
            for i_id, i_title in zip(sorted_ids, sorted_titles):
                if i_id not in item_id_to_title:
                    item_id_to_title[i_id] = i_title
        else:
            sorted_times, sorted_ids, sorted_titles, count = [], [], [], 0

        has_number = any(isinstance(item, (int, float, complex)) for item in sorted_titles)
        if has_number:
            print(has_number)  # True
        # --- E. 存入用户结果 ---
        final_user_data.append({
            'user_id': user_id,
            'history_title_list': sorted_titles,
            'history_id_list': sorted_ids,
            'history_item_time': sorted_times,
            'history_num': count
        })

    # --- 保存文件 1: 用户历史 ---
    print(f"3. 正在保存用户历史文件: {history_output_file}")
    user_df = pd.DataFrame(final_user_data)
    cols = ['user_id', 'history_title_list', 'history_id_list', 'history_item_time', 'history_num']
    user_df = user_df[cols]
    user_df.to_csv(history_output_file, index=False)

    # --- 处理热门 Item (Top 1%) ---
    print("4. 正在计算 Top 1% 热门 Item...")
    
    # 获取总的不同 Item 数量
    total_unique_items = len(global_item_counter)
    
    # 计算 Top 1% 的数量 (向上取整，至少保留1个)
    top_n_count = int(total_unique_items * 0.01)
    if top_n_count < 1:
        top_n_count = 1
    
    print(f"   总 Item 数: {total_unique_items}, 截取 Top 1%: {top_n_count} 个")

    # 获取出现次数最多的前 N 个
    # most_common 返回列表: [(item_id, count), ...]
    top_items = global_item_counter.most_common(top_n_count)

    # 转换为 DataFrame
    popular_data = []
    for item_id, count in top_items:
        popular_data.append({
            'item_id': item_id,
            'item_title': item_id_to_title.get(item_id, 'Unknown'),
            'interaction_count': count
        })
    
    pop_df = pd.DataFrame(popular_data)

    # --- 保存文件 2: 热门 Item ---
    print(f"5. 正在保存热门 Item 文件: {popular_output_file}")
    pop_df.to_csv(popular_output_file, index=False)
    
    print("\n=== 全部完成 ===")
    print("用户历史预览:")
    print(user_df.head(2))
    print("\n热门 Item 预览:")
    print(pop_df.head())

# --- 运行配置 ---
input_csv = '/mnt/tidal-sh01/usr/xiayu6/xiayu/LaRec/data/train/Musical_Instruments_5_2015-1-2018-11.csv'      # 输入
output_history = '/mnt/tidal-sh01/usr/xiayu6/xiayu/LaRec/data/impl/Musical_Instruments.csv' # 输出1：用户历史
output_popular = '/mnt/tidal-sh01/usr/xiayu6/xiayu/LaRec/data/impl/Musical_Instruments_popular_items_top_1_percent.csv' # 输出2：热门榜单

if __name__ == '__main__':
    process_history_and_popular_items(input_csv, output_history, output_popular)