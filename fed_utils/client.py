import transformers
import os
from datasets import load_dataset
import copy
from collections import OrderedDict
import torch
from peft import (
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)

class GeneralClient:
    def __init__(self, client_id, model, data_path, output_dir):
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