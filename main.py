import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"
from typing import List
from tqdm import tqdm
import fire
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaTokenizer, LlamaForCausalLM, GPT2Tokenizer, GPT2Model, GPT2LMHeadModel, AutoConfig
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_int8_training,
    PeftModel,
    AdaLoraConfig,
    AdaLoraModel,
)
# 导入联邦学习相关的自定义工具函数
from fed_utils import FedMABController
import datasets
from utils.prompter import Prompter
import numpy as np
import random
import copy

def fl_finetune(
        # --- 模型与数据参数 ---
        global_model: str = 'huggyllama/llama-7b', # 全局预训练模型路径
        data_path: str = './data',                 # 本地数据根目录
        output_dir: str = './fedgpt-llama7b-5-2/', # 结果输出路径
        # --- 联邦学习 (FL) 超参数 ---
        client_selection_strategy: str = 'random', # 客户端选择策略（默认随机）
        client_selection_frac: float = 1,          # 每轮参与训练的客户端比例
        num_communication_rounds: int = 5,         # 联邦通信总轮数
        num_clients: int = 10,                     # 总客户端数量
        # --- 本地训练超参数 ---
        local_batch_size: int = 128,               # 累计 batch 大小
        local_micro_batch_size: int = 16,          # 显卡实际运行的微 batch 大小
        local_num_epochs: int = 3,                 # 每个客户端本地训练的 epoch 数
        local_learning_rate: float = 3e-4,         # 本地学习率
        local_val_set_size: int = 0,               # 本地验证集大小
        local_save_steps: int = 3,
        cutoff_len: int = 512,                     # 最大序列长度
        # --- LoRA 超参数 ---
        lora_r: int = 32,                          # 全局模型LoRA 的秩 (Rank)
        lora_alpha: int = 64,                      # LoRA 的缩放系数
        lora_dropout: float = 0.05,
        lora_target_modules: List[str] = [         # 需要注入 LoRA 的层
            "q_proj",
            "v_proj",
        ],
        # --- LLM 微调细节参数 ---
        train_on_inputs: bool = True,              # 是否在输入上计算 Loss
        group_by_length: bool = False,             # 是否按长度分组以加速训练
        resume_from_checkpoint: str = None, 
        prompt_template_name: str = "alpaca",      # 提示词模板
        # --- 聚合模式 ---
        stacking: bool = False,                    # 是否使用堆叠聚合模式
        # --- 评估 ---
        dev_data_path: str = './mmlu_test_1444.jsonl',
        # --- 异构性 (Heterogeneous) 配置 ---
        heter: bool = False,                       # 是否开启异构 LoRA（不同客户端不同 Rank）
        local_ranks: List[int] = [64, 32, 16, 16, 8, 8, 4, 4, 4, 4], # 对应每个客户端的 Rank 分配
        zero_padding: bool = True,
        Adalora: bool = False,                     # 是否使用 AdaLora
        full: bool = False,                         # 是否进行全参数微调
        device_str: str = "high high mid mid mid low low low low low",                # 训练设备的等级(低、中、高端)
        mab_strategy: str = "ucb"
):
    # 打印配置信息（仅在主进程打印）
    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        print(f"Federated Finetuning LLM-LoRA with params:\n...")

    assert (global_model), "Please specify a --global_model"

    # 数据路径拼接，确保每个客户端有对应的数据文件
    data_path = os.path.join(data_path, str(num_clients))
    assert os.path.exists(data_path), "Please generate the data files for each client"

    # --- 设置全局模型与分词器 ---
    gradient_accumulation_steps = local_batch_size // local_micro_batch_size
    prompter = Prompter(prompt_template_name)
    device_map = "auto"
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world_size != 1 # 是否分布式训练
    if ddp:
        device_map = {"": int(os.environ.get("LOCAL_RANK") or 0)}
        gradient_accumulation_steps = gradient_accumulation_steps // world_size

    # # 根据模型名称加载对应的模型架构
    # if global_model == 'gpt2':
    #     model = GPT2LMHeadModel.from_pretrained(global_model, torch_dtype=torch.float32, device_map=device_map)
    # elif global_model == 'google/gemma-2b' or global_model == 'google/gemma-7b':
    #     model = AutoModelForCausalLM.from_pretrained(global_model, torch_dtype=torch.float32, device_map=device_map, token='your token')
    # else:
    #     model = LlamaForCausalLM.from_pretrained(global_model, torch_dtype=torch.float32, device_map=device_map, token="your token")

    # # 加载对应的分词器并设置 padding
    # if global_model == 'gpt2':
    #     tokenizer = GPT2Tokenizer.from_pretrained(global_model)
    # elif global_model == 'google/gemma-2b' or global_model == 'google/gemma-7b':
    #     tokenizer = AutoTokenizer.from_pretrained(global_model, token='your_token')
    # else:
    #     tokenizer = LlamaTokenizer.from_pretrained(global_model, token="your_token")

    # 1. 加载 Tokenizer (自动识别)
    tokenizer = AutoTokenizer.from_pretrained(
        global_model, 
        trust_remote_code=True,
        use_fast=False # Llama 系列建议设为 False 提高稳定性
    )
    # 确保有 pad_token，防止聚合时报错
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. 加载 Model (自动识别)
    if 'gpt2' in global_model.lower():
        model = GPT2LMHeadModel.from_pretrained(global_model, torch_dtype=torch.float32, device_map=device_map)
    else:
        # 这一段可以通杀 TinyLlama, Llama, Llama2 和 Gemma
        model = AutoModelForCausalLM.from_pretrained(
            global_model,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32, # A800 建议用 float16 加速
            device_map=device_map,
            trust_remote_code=True
            # token=token # 离线环境下建议去掉 token 参数，或仅在需要时传入
        )
        

    tokenizer.pad_token_id = 0
    tokenizer.padding_side = "left" # LLM 生成式任务通常左填充

    # 定义数据处理逻辑：分词与 Label 生成
    def tokenize(prompt, add_eos_token=True):
        result = tokenizer(prompt, truncation=True, max_length=cutoff_len, padding=False, return_tensors=None)
        if (result["input_ids"][-1] != tokenizer.eos_token_id and len(result["input_ids"]) < cutoff_len and add_eos_token):
            result["input_ids"].append(tokenizer.eos_token_id)
            result["attention_mask"].append(1)
        result["labels"] = result["input_ids"].copy()
        return result

    def generate_and_tokenize_prompt(data_point):
        # 根据不同的数据集路径格式，生成对应的 prompt 字符串
        # Dolly 格式：{"instruction": ..., "context": ..., "response": ...}
        if data_path == './data/10':
            full_prompt = prompter.generate_prompt(data_point["instruction"], data_point["context"], data_point["response"])
        # WizardLM 和 Mixtral 格式：{"instruction": ..., "input": ..., "output": ...}，但 input 可能是空的
        elif data_path == './data_wiz/10' or data_path == './data_mix/20':
            full_prompt = prompter.generate_prompt(data_point["instruction"], None, data_point["output"])
        # 其他格式：{"instruction": ..., "input": ..., "output": ...}，input 不为空
        else:
            full_prompt = prompter.generate_prompt(data_point["instruction"], data_point["input"], data_point["output"])

        tokenized_full_prompt = tokenize(full_prompt)
        # 如果不希望在 input 部分计算 Loss，则将对应 Label 设为 -100
        if not train_on_inputs:
            user_prompt = prompter.generate_prompt(data_point["instruction"], data_point["context"])
            tokenized_user_prompt = tokenize(user_prompt, add_eos_token=False)
            user_prompt_len = len(tokenized_user_prompt["input_ids"])
            tokenized_full_prompt["labels"] = [-100] * user_prompt_len + tokenized_full_prompt["labels"][user_prompt_len:]
        return tokenized_full_prompt

    config_ori = None
    config = None
    # --- 初始化全局 LoRA 配置 ---
    if full == False:
        if stacking == False:
            if zero_padding:
                # config_ori: 全局 LoRA 配置对象 lora_alpha: 缩放系数 target_modules: 需要注入 LoRA 的层 local_ranks: 每个客户端的 Rank 分配列表
                config_ori = LoraConfig(base_model_name_or_path=global_model, r=max(local_ranks), lora_alpha=lora_alpha * max(local_ranks), 
                                        target_modules=lora_target_modules, lora_dropout=lora_dropout, bias="none", task_type="CAUSAL_LM")
            else:
                config = LoraConfig(base_model_name_or_path=global_model, r=lora_r, lora_alpha=lora_alpha, target_modules=lora_target_modules, 
                                    lora_dropout=lora_dropout, bias="none", task_type="CAUSAL_LM")
                model = get_peft_model(model, config) # 将 LoRA 注入模型
        else:
            config_ori = LoraConfig(base_model_name_or_path=global_model, r=lora_r * num_clients, lora_alpha=lora_alpha * num_clients, 
                                    target_modules=lora_target_modules, lora_dropout=lora_dropout, bias="none", task_type="CAUSAL_LM")

    if not ddp and torch.cuda.device_count() > 1:
        model.is_parallelizable = True
        model.model_parallel = True

    print("The process of federated instruction-tuning has started..")
    output_dir = os.path.join(output_dir, str(num_clients))
    acc_list = []

    cfg = {
        'max_rank': lora_r,
        'num_clients': num_clients,
        'client_selection_strategy': client_selection_strategy,
        'client_selection_frac': client_selection_frac,
        'output_dir': output_dir,
        'num_communication_rounds': num_communication_rounds,
        'heter': heter,
        'zero_padding': zero_padding,
        'stacking': stacking,
        'base_model_name_or_path': global_model,
        'full': full,
        'Adalora': Adalora,
    }

    lora_cfg = {
        'lora_r': lora_r,
        'lora_alpha': lora_alpha,
        'lora_dropout': lora_dropout,
        'lora_target_modules': lora_target_modules,
        'lora_bias': "none",
        'lora_task_type': "CAUSAL_LM",
    }

    controller = FedMABController(global_model, model, tokenizer, cfg, lora_cfg, data_path,output_dir, generate_and_tokenize_prompt,
                 local_val_set_size, local_micro_batch_size, gradient_accumulation_steps, local_num_epochs,
                 local_learning_rate, group_by_length, ddp, dev_data_path, prompter, device_map, device_str, config_ori, config, mab_strategy) 


    # --- 联邦学习核心循环 (通信轮数) ---
    for epoch in tqdm(range(num_communication_rounds)):
        # 决策
        model_clients, client_configs = controller.on_round_begin(epoch)
        # 执行
        round_meta = controller.train_clients(model_clients, client_configs, epoch)
        # 反馈
        current_acc = controller.on_round_end(round_meta, epoch)

        acc_list.append(current_acc)

    # 打印最终结果
    controller.print_results()


    # --- 训练结束，记录日志 ---
    print(acc_list)          
    filename = output_dir + 'log.txt'
    file = open(filename,'a')
    for i in range(len(acc_list)):
        s = str(acc_list[i]).replace('[','').replace(']','')
        s = s.replace("'",'').replace(',','') +'\n'
        file.write(s)
    file.close()
    print("Log Saved")

if __name__ == "__main__":
    fire.Fire(fl_finetune) # 使用 fire 库将函数转换为命令行工具