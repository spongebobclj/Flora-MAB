import os
import json
import random
import fire
from datasets import load_dataset
from tqdm import tqdm

def prepare_alpaca_data(num_clients=10, data_dir="./data", dataset_name="tatsu-lab/alpaca"):
    """
    下载数据集并为 FL 客户端进行切分
    """
    print(f"正在下载数据集: {dataset_name}...")
    # 下载数据集
    dataset = load_dataset(dataset_name, split='train')
    
    # 将数据集转为列表以便处理
    all_data = []
    for item in dataset:
        all_data.append({
            "instruction": item.get("instruction", ""),
            "input": item.get("input", ""),
            "output": item.get("output", "")
        })
    
    # 随机打乱数据 (确保 IID)
    random.shuffle(all_data)
    
    # 计算每个客户端的数据量
    total_size = len(all_data)
    num_samples_per_client = total_size // num_clients
    
    # 创建保存目录，例如 ./data/10
    save_path = os.path.join(data_dir, dataset_name, str(num_clients))
    if not os.path.exists(save_path):
        os.makedirs(save_path)
        print(f"创建目录: {save_path}")

    print(f"总数据量: {total_size}, 每个客户端分配约: {num_samples_per_client} 条")

    # 开始切分并保存
    print(f"开始切分数据并保存至 {save_path}...")
    
    # 使用 tqdm 包装循环
    for client_id in tqdm(range(num_clients), desc="Partitioning Data"):
        start_idx = client_id * num_samples_per_client
        if client_id == num_clients - 1:
            client_data = all_data[start_idx:]
        else:
            end_idx = start_idx + num_samples_per_client
            client_data = all_data[start_idx:end_idx]
        
        file_name = f"local_training_{client_id}.json"
        with open(os.path.join(save_path, file_name), 'w') as f:
            json.dump(client_data, f)
            
    print(f"✅ 所有 {num_clients} 个客户端的数据已就绪！存储位置: {save_path}")

if __name__ == "__main__":
    fire.Fire(prepare_alpaca_data)