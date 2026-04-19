import transformers
import os
import numpy as np
from datasets import load_dataset
import copy
from collections import OrderedDict
import torch
from peft import (
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)

class GeneralClient:
    def __init__(self, client_id, model, data_path, output_dir, cpu_load, communication_capability,
                 gamma_ema: float = 0.8, gamma_time: float = 0.2, alpha: float = 0.6, beta: float = 0.4):
        """
        初始化客户端
        :param client_id: 客户端唯一 ID
        :param model: 全局下发的基座模型 + LoRA 结构
        :param data_path: 本地数据存放的总目录
        :param output_dir: 训练结果存储目录
        """
        self.client_id = client_id
        self.model = model
        # 准确定位该客户端对应的本地训练数据文件
        self.local_data_path = os.path.join(data_path, "local_training_{}.json".format(self.client_id))
        self.local_data = load_dataset("json", data_files=self.local_data_path)
        self.output_dir = output_dir
        # 定义本地训练过程中的临时输出路径
        self.local_output_dir = os.path.join(self.output_dir, "trainer_saved", "local_output_{}".format(self.client_id))
        self.params_dict_old = {}
        
        # 04.15 新模块，添加延迟模拟 
        # 客户端硬件能力模拟
        self.cpu_load = cpu_load  # 模拟 CPU 负载，范围 [0, 1]，值越大表示负载越重
        self.communication_capability = communication_capability # 模拟通信能力，范围 [0, 1]，值越大表示通信能力越强

        # MAB模块属性
        self.lora_rank_candidates = [2, 4, 8, 16, 32, 64]
        self.rank_index_map = {r:i for i, r in enumerate(self.lora_rank_candidates)}
        self.num_arms = len(self.lora_rank_candidates) # MAB 的臂数等于 LoRA rank 的候选数量
        self.counts = np.zeros(self.num_arms, dtype=int) # 每个臂被选择的次数

        # MAB学习参数, 此处使用UCB算法
        self.values = np.zeros(self.num_arms) # 每个臂的平均奖励估计值
        self.action_counts = np.zeros(self.num_arms) # 每个臂被选择的次数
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

        self.capability_factor = self.get_client_capability_factor() # 综合能力因子，用于奖励计算

    def get_client_capability_factor(self):
        """计算客户端综合能力因子：CPU越差、网络越差，因子越大"""
        # 此处使用非线性的函数来模拟能力对奖励的影响，CPU负载越高、通信能力越差，因子增长越快，体现出性能瓶颈的影响
        # CPU因子
        if self.cpu_load > 0.75:
            cpu_factor = 128 * (self.cpu_load-0.75) ** 4 + 32 * (self.cpu_load-0.75) ** 3 + 8 * (self.cpu_load-0.75) ** 2 + 4 * (self.cpu_load-0.75) + 4.4
        elif self.cpu_load > 0.5:
            cpu_factor = 32 * (self.cpu_load-0.5) ** 3 + 8 * (self.cpu_load-0.5) ** 2 + 4 * (self.cpu_load-0.5) + 2.5
        elif self.cpu_load > 0.25:
            cpu_factor = 8 * (self.cpu_load-0.25) ** 2 + 4 * (self.cpu_load-0.25) + 1
        else:
            cpu_factor = 4 * self.cpu_load

        # 通信因子
        if self.communication_capability < 0.25:
            communication_factor = 64 * (0.25-self.communication_capability) ** 4 + 16 * (0.25-self.communication_capability) ** 3 + 4 * (0.25-self.communication_capability) ** 2 + 2 * (self.communication_capability) + 2.2
        elif self.communication_capability < 0.5:
            communication_factor = 16 * (0.5-self.communication_capability) ** 3 + 4 * (0.5-self.communication_capability) ** 2 + 2 * (0.5-self.communication_capability) + 1.25
        elif self.communication_capability < 0.75:
            communication_factor = 4 * (0.75-self.communication_capability) ** 2 + 2 * (0.75-self.communication_capability) + 0.5
        else:
            communication_factor = 2 * (1-self.communication_capability)

        return cpu_factor * communication_factor


    # ======================
    # 🆕 【MAB核心】选择LoRA秩（学习选择，不是固定分配）, UCB
    # ======================
    def select_arm(self) -> int:
        # 先把所有arm都试一遍
        for arm in range(self.num_arms):
            if self.action_counts[arm] == 0:
                return arm
        # 计算UCB值，选择最大值对应的arm
        total_counts = np.sum(self.action_counts)
        ucb_values = self.values + np.sqrt(2 * np.log(total_counts) / (self.action_counts + 1e-6))
        return np.argmax(ucb_values)

    # 更新奖励（完全保留你师兄的公式）
    def update(self, arm: int, current_time: float, global_accuracy_delta: float):
        # 更新指数移动平均时间
        if self.historical_time_ema == 0:
            self.historical_time_ema = current_time
        else:
            self.historical_time_ema = self.gamma_ema * current_time + (1 - self.gamma_ema) * self.historical_time_ema

        # 时间惩罚
        Time_Penalty = self.historical_time_ema + 1e-6
        
        # 准确率奖励
        accuracy_reward = self.beta * global_accuracy_delta / 100
        
        # 最终奖励
        total_reward = accuracy_reward / Time_Penalty

        # 更新计数和价值
        self.counts[arm] += 1
        self.values[arm] = ((self.counts[arm] - 1) * self.values[arm] + total_reward) / self.counts[arm]

    # ======================
    # ✅ 【借鉴原代码】训练逻辑 + 🆕 MAB秩分配
    # ======================
    def train(self, global_parameters, lr, logger, cfg):
        metric = Metric()
        # 🆕 MAB自主选择当前客户端的最优LoRA秩（学习出来的，不是固定的）
        lora_rank = self.select_lora_rank()

        # ✅ 【借鉴原代码】模型初始化（Flora固定基座，仅LoRA秩动态变化）
        model = models.FloraModel(lora_rank=lora_rank).to(cfg["device"])
        model.load_state_dict(global_parameters)
        model.train()
        optimizer = make_optimizer(model, lr)
        delay_factor = self.capability_factor

        total_loss = 0
        total_correct = 0
        total_samples = 0

        # ✅ 【借鉴原代码】训练循环 + 延迟模拟
        for local_epoch in range(1, cfg['num_epochs']['local'] + 1):
            for i, input in enumerate(self.data_loader):
                # 模拟硬件延迟（原代码照搬）
                time.sleep(0.001 * delay_factor * np.random.lognormal(mean=0, sigma=0.3))

                # 数据预处理（原代码照搬）
                input = collate(input)
                input_size = input['img'].size(0)
                input['label_split'] = torch.tensor(self.label_split)
                input = to_device(input, cfg['device'])

                # 训练步骤（原代码照搬）
                optimizer.zero_grad()
                output = model(input)
                loss = output['loss']
                loss.backward()
                clip_grad_norm_(model.parameters(), 1)
                optimizer.step()

                # 记录指标
                evaluation = metric.evaluate(cfg['metric_name']['train']['Local'], input, output)
                logger.append(evaluation, 'train', n=input_size)
                
                # 统计奖励用指标
                total_loss += loss.item() * input_size
                total_correct += evaluation['acc'] * input_size
                total_samples += input_size

        # 🆕 计算MAB奖励：准确率越高、延迟越低，奖励越高
        accuracy = total_correct / total_samples
        delay_penalty = 0.1 * delay_factor  # 硬件越差，惩罚越高
        reward = accuracy - delay_penalty
        
        # 🆕 MAB学习更新：记住这个秩好不好
        self.update_mab(reward)

        return model.state_dict(), lora_rank, reward

    def preprare_local_dataset(self, generate_and_tokenize_prompt, local_val_set_size):
        """
        准备本地数据集：包括清洗、分词、以及划分验证集
        """
        if local_val_set_size > 0:
            # 如果需要验证集，则进行 split
            local_train_val = self.local_data["train"].train_test_split(
                test_size=local_val_set_size, shuffle=True, seed=42
            )
            self.local_train_dataset = (
                local_train_val["train"].shuffle().map(generate_and_tokenize_prompt)
            )
            self.local_eval_dataset = (
                local_train_val["test"].shuffle().map(generate_and_tokenize_prompt)
            )
        else:
            # 不需要验证集，直接全量训练
            self.local_train_dataset = self.local_data["train"].shuffle().map(generate_and_tokenize_prompt)
            self.local_eval_dataset = None
        self.local_val_set_size = local_val_set_size

    def build_local_trainer(self,
                            tokenizer,
                            local_micro_batch_size,
                            gradient_accumulation_steps,
                            local_num_epochs,
                            local_learning_rate,
                            group_by_length,
                            ddp):
        """
        构建本地训练器 (HuggingFace Trainer)
        """
        # 配置训练参数（学习率、Epoch、BatchSize 等）
        self.train_args = transformers.TrainingArguments(
            per_device_train_batch_size=local_micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=0,
            num_train_epochs=local_num_epochs,
            learning_rate=local_learning_rate,
            fp16=True, # 开启半精度训练，节省显存
            logging_steps=1,
            optim="adamw_torch",
            evaluation_strategy="steps" if self.local_val_set_size > 0 else "no",
            save_strategy="steps",
            eval_steps=200 if self.local_val_set_size > 0 else None,
            save_steps=5000000, # 设为一个极大值，避免训练中产生冗余的 checkpoint 文件
            output_dir=self.local_output_dir,
            save_total_limit=1,
            load_best_model_at_end=True if self.local_val_set_size > 0 else False,
            ddp_find_unused_parameters=False if ddp else None,
            group_by_length=group_by_length,
            dataloader_drop_last=False
        )
        # 实例化 Trainer
        self.local_trainer = transformers.Trainer(
            model=self.model,
            train_dataset=self.local_train_dataset,
            eval_dataset=self.local_eval_dataset,
            args=self.train_args,
            data_collator=transformers.DataCollatorForSeq2Seq(
                tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
            ),
        )

    def initiate_local_training(self):
        """
        训练前的准备工作：快照旧权重
        """
        self.model.config.use_cache = False # 训练时关闭缓存（生成时才开启）
        
        # 核心操作：保存一份训练前的 LoRA 权重快照 (params_dict_old)
        # 这样训练完后，我们可以对比出到底学到了什么
        self.params_dict_old = copy.deepcopy(
            OrderedDict((name, param.detach()) for name, param in self.model.named_parameters() if
                        "default" in name))
        
        self.params_dict_new = OrderedDict((name, param.detach()) for name, param in self.model.named_parameters() if
                                           "default" in name)
        
        # 重写 state_dict 方法，确保只提取 PEFT (LoRA) 部分的权重，而不去动基座模型
        self.model.state_dict = (
            lambda instance, *_, **__: get_peft_model_state_dict(
                instance, self.params_dict_new, "default"
            )
        ).__get__(self.model, type(self.model))

    def train(self):
        """
        开始本地训练
        """
        self.local_trainer.train()

    def terminate_local_training(self, epoch, local_dataset_len_dict, previously_selected_clients_set):
        """
        本地训练结束后的处理：保存权重、统计信息、恢复模型状态
        """
        # 记录本地训练的数据量（用于 FedAvg 的加权平均）
        local_dataset_len_dict[self.client_id] = len(self.local_train_dataset)
        
        # 提取训练后的新权重
        new_adapter_weight = self.model.state_dict()
        single_output_dir = os.path.join(self.output_dir, str(epoch), "local_output_{}".format(self.client_id))
        os.makedirs(single_output_dir, exist_ok=True)
        
        # 将本地学到的 LoRA 权重保存为 pytorch_model.bin
        torch.save(new_adapter_weight, single_output_dir + "/pytorch_model.bin")

        # 关键操作：将模型权重恢复到训练前的状态 (或根据策略重置)
        # 这样可以防止本地模型对下一次联邦轮次产生干扰
        older_adapter_weight = get_peft_model_state_dict(self.model, self.params_dict_old, "default")
        set_peft_model_state_dict(self.model, older_adapter_weight, "default")
        
        # 更新已参与训练的客户端集合
        previously_selected_clients_set = previously_selected_clients_set | set({self.client_id})
        last_client_id = self.client_id

        return self.model, local_dataset_len_dict, previously_selected_clients_set, last_client_id