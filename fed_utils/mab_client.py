import copy
import torch
import numpy as np
import random


class UCBBandit:
    def __init__(self, max_rank, gamma_ema: float = 0.5, gamma_time: float = 0.5, alpha: float = 0.5, beta: float = 0.5):
        # MAB模块属性
        self.max_rank = max_rank
        self.lora_rank_rate_candidates = [0.2, 0.4, 0.6, 0.8, 1.0]
        self.rank_index_map = {r:i for i, r in enumerate(self.lora_rank_rate_candidates)}
        self.num_arms = len(self.lora_rank_rate_candidates) # MAB 的臂数等于 LoRA rank 的候选数量

        # MAB学习参数, 此处使用UCB算法
        self.values = np.zeros(self.num_arms) # 每个臂的平均奖励估计值
        self.action_counts = np.zeros(self.num_arms, dtype=int) # 每个臂被选择的次数
        self.historical_time_ema = 0.0 # 训练时间的指数移动平均，用于奖励计算中的延迟惩罚
        ### 历史时间指数移动平均
        self.historical_time_ema = 0.0
        ### ema计算中历史时间权重
        self.gamma_ema = gamma_ema
        ### 历史时间权重
        self.gamma_time = gamma_time
        ### 时间奖励权重
        self.alpha = alpha
        ### 准确率奖励权重
        self.beta = beta

    # ======================
    # 🆕 【MAB核心】选择LoRA秩（学习选择，不是固定分配）, UCB
    # ======================
    def select_arm(self, mab_strategy) -> int:
        # 模式1：随机选择
        if mab_strategy == 'random':
            return random.randint(0, self.num_arms - 1)

        # 模式2：UCB选择
        if mab_strategy == 'ucb':
            # 先把所有arm都试一遍
            for arm in range(self.num_arms):
                if self.action_counts[arm] == 0:
                    return arm
            # 计算UCB值，选择最大值对应的arm
            total_counts = np.sum(self.action_counts)
            ucb_values = self.values + np.sqrt(2 * np.log(total_counts) / (self.action_counts + 1e-6))
            return np.argmax(ucb_values)

    # 更新奖励
    def update(self, arm: int, current_time: float, global_accuracy_delta: float):
        # 更新指数移动平均时间
        if self.historical_time_ema == 0:
            self.historical_time_ema = current_time
        else:
            self.historical_time_ema = self.gamma_ema * current_time + (1 - self.gamma_ema) * self.historical_time_ema

        # 时间惩罚
        Time_Penalty = self.historical_time_ema + 1e-6
        
        # 准确率奖励
        accuracy_reward = self.beta * global_accuracy_delta 
        
        # 最终奖励
        total_reward = accuracy_reward / Time_Penalty

        # 更新计数和价值
        self.action_counts[arm] += 1
        self.values[arm] = ((self.action_counts[arm] - 1) * self.values[arm] + total_reward) / self.action_counts[arm]
