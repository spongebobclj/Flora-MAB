'''此文件定义了客户端和多臂老虎机MAB控制器的类，用于在联邦学习中选择客户端并更新奖励。'''
import numpy as np
import os
import matplotlib.pyplot as plt
import torch
import copy
import time
from .client import GeneralClient
from .client_participation_scheduling import client_selection
from .model_aggregation import FedAvg
from .evaluation import global_evaluation
from .mab_client import UCBBandit
from transformers import AutoConfig
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_int8_training,
    PeftModel,
    AdaLoraConfig,
    AdaLoraModel,
)

class FedMABController:
    def __init__(self, global_model_path, model, tokenizer, cfg, lora_cfg, data_path, output_dir,generate_and_tokenize_prompt,
                 local_val_set_size, local_micro_batch_size, gradient_accumulation_steps, local_num_epochs,
                 local_learning_rate, group_by_length, ddp, dev_data_path, prompter, device_map, device_str, config_ori, config, mab_strategy):
        # 模型与基础组件
        self.global_model_path = global_model_path
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = cfg # 包含num_clients, max_rank, cpu_load, communication_capability等配置项
        self.lora_cfg = lora_cfg # 包含lora_alpha, lora_target_modules, lora_dropout, lora_bias, lora_task_type等配置项
        self.data_path = data_path
        self.output_dir = output_dir
        self.generate_and_tokenize_prompt = generate_and_tokenize_prompt
        self.local_val_set_size = local_val_set_size
        self.local_micro_batch_size = local_micro_batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.local_num_epochs = local_num_epochs
        self.local_learning_rate = local_learning_rate
        self.group_by_length = group_by_length
        self.ddp = ddp
        self.local_ranks = [0 for _ in range(10)] # 保存每轮选择的客户端的秩
        self.dev_data_path = dev_data_path
        self.prompter = prompter
        self.device_map = device_map
        self.device_str = device_str
        self.config_ori = config_ori
        self.config = config
        self.split_order = [2**-i for i in range(5)][::-1] # 可选的秩比例列表，MAB的臂就是从这个列表中选择一个比例来确定秩，保证为2的幂次
        self.mab_strategy = mab_strategy # MAB策略，默认为UCB

        # 客户端配置
        self.num_clients = cfg.get('num_clients', 10)
        self.client_selection_strategy = cfg.get('client_selection_strategy', 'random') # 客户端选择策略，默认为random
        self.client_selection_frac = cfg.get('client_selection_frac', 1) # 每轮选择的客户端比例

        self.max_rank = cfg.get('max_rank', 64) # 最大秩, 通过最大秩和比例的方式控制客户端的选择范围
        self.alpha = cfg.get('alpha', 0.6) # 准确率权重
        self.beta = cfg.get('beta', 0.4) # 时间惩罚权重
        self.gamma_ema = cfg.get('gamma_ema', 0.8) # EMA的衰减因子
        self.gamma_time = cfg.get('gamma_time', 0.2) # 时间惩罚的衰减因子
        self.mab_agents = [
            UCBBandit(
                      max_rank=self.max_rank,
                      alpha=self.alpha, 
                      beta=self.beta, 
                      gamma_ema=self.gamma_ema,
                      gamma_time=self.gamma_time)
            for _ in range(self.num_clients)
        ]

        # 初始化全局代理
        self.global_config = LoraConfig(
            r=self.max_rank,
            lora_alpha=lora_cfg['lora_alpha'],
            target_modules=lora_cfg['lora_target_modules'],
            lora_dropout=lora_cfg['lora_dropout'],
            bias=lora_cfg['lora_bias'],
            task_type=lora_cfg['lora_task_type']
        )

        # 状态追踪
        self.last_global_accuracy = 0.0
        self.global_accuracy = 0.0
        self.rank_history = np.zeros((cfg['num_communication_rounds'], cfg['num_clients']))
        self.time_history = np.zeros((cfg['num_communication_rounds'], cfg['num_clients']))
        self.acc_history = []

    # 规划函数
    def on_round_begin(self, epoch):
        # 确定参与者
        selected_ids = client_selection(self.num_clients, self.client_selection_frac, 
                                        self.client_selection_strategy, other_info=epoch)
        # 客户端待配置的模型及参数列表
        self.model_clients = {}
        self.client_configs = {}
        self.mab_configs = {}

        for client_id in selected_ids:
            # MAB决策
            arm_idx = self.mab_agents[client_id].select_arm(self.mab_strategy)
            rate = self.split_order[arm_idx]
            current_rank = int(self.max_rank * rate)

            # 记录决策历史
            self.rank_history[epoch, client_id] = current_rank
            self.local_ranks[client_id] = current_rank
            print(f"Client_{client_id} selects arm {arm_idx} with rank {current_rank}")

            if self.cfg['full'] == False:
                if self.cfg['Adalora']:
                    self.client_configs[client_id] = AdaLoraConfig(
                        r=current_rank,
                        lora_alpha=self.lora_cfg['lora_alpha'],
                        target_modules=self.lora_cfg['lora_target_modules'],
                        lora_dropout=self.lora_cfg['lora_dropout'],
                        bias=self.lora_cfg['lora_bias'],
                        task_type=self.lora_cfg['lora_task_type'],
                        base_model_name_or_path=self.cfg['base_model_name_or_path']
                    )
                    self.model_clients[client_id] = copy.deepcopy(self.model)
                    self.model_clients[client_id] = get_peft_model(self.model_clients[client_id], self.client_configs[client_id])
                else:
                    if self.cfg['stacking'] or self.cfg['heter']:
                        self.client_configs[client_id] = LoraConfig(
                            r=current_rank,
                            lora_alpha=self.lora_cfg['lora_alpha'],
                            target_modules=self.lora_cfg['lora_target_modules'],
                            lora_dropout=self.lora_cfg['lora_dropout'],
                            bias=self.lora_cfg['lora_bias'],
                            task_type=self.lora_cfg['lora_task_type']
                        )
                    self.model_clients[client_id] = copy.deepcopy(self.model)
                    self.model_clients[client_id] = get_peft_model(self.model_clients[client_id], self.client_configs[client_id])
            else:
                self.model_clients[client_id] = self.model

            self.mab_configs[client_id] = {
                'rank': current_rank,
                'arm': arm_idx
            }

        return self.model_clients, self.client_configs
                    

    def train_clients(self, model_clients, client_configs, epoch):
        round_meta = [] # 用于存储MAB更新需要的元信息
        tier_list = list(self.device_str.split())

        self.previously_selected_clients_set = set()
        self.local_dataset_len_dict = {} # 建议存到 self，方便后面调用

        for client_id, config in model_clients.items():
            # 实例化客户端
            client = GeneralClient(client_id, model_clients[client_id], self.data_path, self.output_dir,
                                   self.gamma_ema, self.gamma_time, self.alpha, self.beta, tier_list[client_id])

            # 训练前准备
            print(f"\nPreparing the local dataset and trainer for Client_{client_id}, , its degree is {tier_list[client_id]}")
            client.preprare_local_dataset(self.generate_and_tokenize_prompt, self.local_val_set_size)
            client.build_local_trainer(self.tokenizer, self.local_micro_batch_size, 
                                        self.gradient_accumulation_steps, self.local_num_epochs, self.local_learning_rate, self.group_by_length, self.ddp)

            print("\nInitiating the local training of Client_{}".format(client_id))
            client.initiate_local_training() # 进行本地训练前的准备工作，例如加载检查点、设置随机种子等

            # 训练并计时
            print("Initiating the local training of Client_{}".format(client_id))
            start_time = time.time()
            client.train() # 执行本地 SGD
            actual_time = time.time() - start_time

            # 记录耗时历史
            self.time_history[epoch, client_id] = actual_time
            print(f"Client_{client_id} finished training in {actual_time:.2f} seconds")

            # 保存元数据信息用于MAB更新
            round_meta.append({
                'client_id': client_id,
                'arm': self.mab_configs[client_id]["arm"], 
                'train_time': actual_time
            })

            # 训练结束，保存本地权重并获取元数据
            print("\nTerminating the local training of Client_{}".format(client_id))
            model_client, local_dataset_len_dict, previously_selected_clients_set, last_client_id = client.terminate_local_training(
                epoch,  self.local_dataset_len_dict,  self.previously_selected_clients_set)
            del client # 释放内存

        return round_meta
            
    def on_round_end(self, round_meta, epoch):
        # 聚合逻辑
        train_clientids = [meta['client_id'] for meta in round_meta]

        # 聚合各客户端上传的 LoRA 权重 (FedAvg)
        print("Collecting the weights of clients and performing aggregation")
        self.model = FedAvg(self.model, train_clientids, self.output_dir,  self.local_dataset_len_dict, epoch, self.cfg['stacking'],
                            self.lora_cfg['lora_r'], self.cfg['heter'], self.local_ranks, self.cfg['zero_padding'], self.cfg['full'])
        
        # 保存本轮聚合后的全局 LoRA 适配器
        if self.cfg['full'] == False:
            if self.cfg['stacking']:
                self.config_ori.save_pretrained(os.path.join(self.output_dir, str(epoch)),
                                            load_in_8bit=False,
                                            torch_dtype=torch.float16, 
                                            device_map=self.device_map)
                # debug 4.24
                self.model = PeftModel.from_pretrained(self.model, os.path.join(self.output_dir, str(epoch)))
            else:
                torch.save(self.model.state_dict(), os.path.join(self.output_dir, str(epoch), "adapter_model.bin"))
                config.save_pretrained(os.path.join(self.output_dir, str(epoch)),
                                       load_in_8bit=False, 
                                       torch_dtype=torch.float16, 
                                       device_map=self.device_map)
        else:
            # 全参数微调下的保存逻辑
            config = AutoConfig.from_pretrained(self.global_model_path)
            self.tokenizer.save_pretrained(os.path.join(self.output_dir, str(epoch)),
                                      load_in_8bit=False, 
                                      torch_dtype=torch.float32, 
                                      device_map=self.device_map)
            config.save_pretrained(os.path.join(self.output_dir, str(epoch)),
                                   load_in_8bit=False, 
                                   torch_dtype=torch.float32, 
                                   device_map=self.device_map)
            print('save model')

        # 评估
        current_acc = global_evaluation(self.model, self.tokenizer, self.prompter, self.dev_data_path)
        print('Acc of Epoch', str(epoch), 'is:', current_acc)
        acc_delta = current_acc - self.last_global_accuracy

        # 更新MAB奖励, 如果是第一轮的话就没有奖励可更新，直接跳过
        if epoch == 0:
            acc_delta = 0.0 # 第一轮没有奖励，保持为0

        print(f"Global accuracy delta for Round {epoch}: {acc_delta:.4f}")
        self.last_global_accuracy = current_acc

        # 如果使用堆叠策略，则在本轮结束前将 LoRA 合并入基座模型
        if self.cfg['stacking']:
            self.model = self.model.merge_and_unload()
            self.model.save_pretrained(os.path.join(self.output_dir, str(epoch) + '/final'), torch_dtype=torch.float32, device_map=self.device_map)

        # 为了节省磁盘，删除除最后一轮外中间轮次的检查点
        if epoch < (self.cfg['num_communication_rounds'] - 1):
            rm_dir = os.path.join(self.output_dir, str(epoch))
            os.system("rm -rf {xxxxx}".format(xxxxx = rm_dir))


        
        for meta in round_meta:
            self.mab_agents[meta['client_id']].update(
                arm=meta['arm'],
                current_time=meta['train_time'],
                global_accuracy_delta=acc_delta
            )
        
        # 记录准确率历史
        self.acc_history.append(current_acc)

        # 打印客户端信息
        print("\nClient information for Round {}:".format(epoch))
        for meta in round_meta:
            client_id = meta['client_id']
            arm_idx = meta['arm']
            train_time = meta['train_time']
            print(f"Client_{client_id} selected arm {arm_idx} with rank {self.local_ranks[client_id]}, "
                  f"training time: {train_time:.2f} seconds, "
                  f"updated accuracy delta: {acc_delta:.4f}")

        return current_acc
    
    def report_and_plot_results(self, save_path="./results_plots"):
        """
        可视化训练结果：打印统计数据并生成趋势图
        """
        if not os.path.exists(save_path):
            os.makedirs(save_path)

        print("\n" + "="*30)
        print("      TRAINING SUMMARY      ")
        print("="*30)
        print(f"Final Accuracy:      {self.global_accuracy:.4f}")
        print(f"Accuracy Improved:   {self.global_accuracy - self.last_global_accuracy:.4f}")
        print(f"Average Training Time: {np.mean(self.time_history[self.time_history > 0]):.2f}s")
        print(f"Average Rank Used:   {np.mean(self.rank_history[self.rank_history > 0]):.1f}")
        print("="*30 + "\n")

        # 创建一个大图包含三个子图
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))

        # --- 图 1: 准确率曲线 ---
        axes[0].plot(range(len(self.acc_history)), self.acc_history, marker='o', color='b', label='Global Accuracy')
        axes[0].set_title("Global Accuracy Trend")
        axes[0].set_xlabel("Communication Round")
        axes[0].set_ylabel("Accuracy")
        axes[0].grid(True)
        axes[0].legend()

        # --- 图 2: Rank 选择热力图 (最能体现 MAB 效果) ---
        # 我们只取有数据的部分 (防止训练提前结束)
        actual_rounds = len(self.acc_history)
        rank_data = self.rank_history[:actual_rounds, :].T # 转置为 (Clients, Rounds)
        
        im = axes[1].imshow(rank_data, aspect='auto', cmap='viridis')
        axes[1].set_title("Rank Selection per Client")
        axes[1].set_xlabel("Communication Round")
        axes[1].set_ylabel("Client ID")
        fig.colorbar(im, ax=axes[1], label='Rank Value')

        # --- 图 3: 训练耗时分布 ---
        avg_time_per_round = np.mean(self.time_history[:actual_rounds, :], axis=1)
        axes[2].bar(range(actual_rounds), avg_time_per_round, color='orange', alpha=0.7)
        axes[2].set_title("Average Training Time per Round")
        axes[2].set_xlabel("Communication Round")
        axes[2].set_ylabel("Time (seconds)")

        plt.tight_layout()
        
        # 保存结果
        plot_file = os.path.join(save_path, f"experiment_results_epoch_{len(self.acc_history)}.png")
        plt.savefig(plot_file)
        print(f"Visualization plots saved to: {plot_file}")
        plt.show()