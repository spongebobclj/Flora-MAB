import sys
import pandas as pd
import numpy as np
import random
import os
import json
import pdb

# 从命令行参数获取客户端数量和是否进行异构分配的标志
num_clients = int(sys.argv[1])  # 客户端总数
diff_quantity = int(sys.argv[2]) # 是否开启非独立同分布(Non-IID)分配

# 设置随机种子，保证每次运行划分的结果一致，方便实验复现
np.random.seed(42)
random.seed(42)

# --- 第一阶段：将原始数据集划分为全局训练集和全局测试集 ---

# 加载原始的 json 数据集
df = pd.read_json("new-databricks-dolly-15k.json", orient='records')
# 按类别排序，确保处理逻辑的一致性
sorted_df = df.sort_values(by=['category'])
grouped = sorted_df.groupby('category')

# 从每个类别中随机抽取10条数据作为测试集（保证测试集覆盖所有类别）
sampled_df = grouped.apply(lambda x: x.sample(n=10))
sampled_df = sampled_df.reset_index(level=0, drop=True)
# 剩余的数据作为训练集
remaining_df = sorted_df.drop(index=sampled_df.index)

sampled_df = sampled_df.reset_index().drop('index', axis=1)
remaining_df = remaining_df.reset_index().drop('index', axis=1)

# 创建数据存储目录，例如 data/10/
data_path = os.path.join("data", str(num_clients))
os.makedirs(data_path, exist_ok=True)

# 保存全局训练集和全局测试集
remaining_df_dic = remaining_df.to_dict(orient='records')
with open(os.path.join(data_path, "global_training.json"), 'w') as outfile:
    json.dump(remaining_df_dic, outfile)

sampled_df_dic = sampled_df.to_dict(orient='records')
with open(os.path.join(data_path, "global_test.json"), 'w') as outfile:
    json.dump(sampled_df_dic, outfile)

# --- 第二阶段：将训练数据分配给各个客户端 ---

if diff_quantity:
    # 【方案 A：Non-IID 分配】使用狄利克雷分布 (Dirichlet Distribution)
    # 这模拟了现实中不同用户对不同类别话题的偏好差异（数据不均衡）
    min_size = 0
    min_require_size = 40 # 确保每个客户端最少有40条数据
    alpha = 0.5           # 狄利克雷系数，越小代表客户端之间数据差异越大

    N = len(remaining_df)
    category_uniques = remaining_df['category'].unique().tolist()
    
    while min_size < min_require_size:
        idx_partition = [[] for _ in range(num_clients)]
        # 对每一个类别进行分配
        for k in range(len(category_uniques)):
            category_rows_k = remaining_df.loc[remaining_df['category'] == category_uniques[k]]
            category_rows_k_index = category_rows_k.index.values
            np.random.shuffle(category_rows_k_index)
            
            # 使用狄利克雷分布产生比例向量
            proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
            
            # 平衡性校验：防止某个客户端分到的总数据量过多
            proportions = np.array([p * (len(idx_j) < N / num_clients) for p, idx_j in zip(proportions, idx_partition)])
            proportions = proportions / proportions.sum()
            proportions = (np.cumsum(proportions) * len(category_rows_k_index)).astype(int)[:-1]
            
            # 将索引分给不同的客户端
            idx_partition = [idx_j + idx.tolist() for idx_j, idx in
                             zip(idx_partition, np.split(category_rows_k_index, proportions))]
            min_size = min([len(idx_j) for idx_j in idx_partition])

        print(f"当前最小客户端样本量: {min_size}")

else:
    # 【方案 B：IID 分配】分片 (Sharding) 模式
    # 这模拟了每个客户端拿到的数据量和类别基本一致的情况
    num_shards_per_clients = 2 # 每个客户端分配2个数据切片
    remaining_df_index = remaining_df.index.values
    # 将索引分成 (2 * 客户端数) 份
    shards = np.array_split(remaining_df_index, int(num_shards_per_clients * num_clients))
    random.shuffle(shards)

    # 组合切片分给客户端
    shards = [shards[i:i + num_shards_per_clients] for i in range(0, len(shards), num_shards_per_clients)]
    idx_partition = [np.concatenate(shards[n]).tolist() for n in range(num_clients)]

# --- 第三阶段：将分配好的索引对应的实际数据保存为本地文件 ---

for client_id, idx in enumerate(idx_partition):
    print("\n Generating the local training dataset of Client_{}".format(client_id))
    sub_remaining_df = remaining_df.loc[idx]
    sub_remaining_df = sub_remaining_df.reset_index().drop('index', axis=1)
    sub_remaining_df_dic = sub_remaining_df.to_dict(orient='records')

    # 每个客户端生成一个独立的 json 文件，如 local_training_0.json
    with open(os.path.join(data_path, "local_training_{}.json".format(client_id)), 'w') as outfile:
        json.dump(sub_remaining_df_dic, outfile)