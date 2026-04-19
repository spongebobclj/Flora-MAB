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
from fed_utils import FedAvg, client_selection, global_evaluation, GeneralClient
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
        lora_r: int = 16,                          # LoRA 的秩 (Rank)
        lora_alpha: int = 32,                      # LoRA 的缩放系数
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
        zero_padding: bool = False,
        Adalora: bool = False,                     # 是否使用 AdaLora
        full: bool = False                         # 是否进行全参数微调
):
    # 打印配置信息（仅在主进程打印）
    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        print(f"Federated Finetuning LLM-LoRA with params:\n...")

    assert (global_model), "Please specify a --global_model"

    # 数据路径拼接，确保每个客户端有对应的数据文件
    data_path = os.path.join(data_path, str(num_clients))
    assert (os.path.exists(data_path), "Please generate the data files for each client")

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

    # --- 初始化全局 LoRA 配置 ---
    if full == False:
        if stacking == False:
            if zero_padding:
                # config_ori: 全局 LoRA 配置对象 lora_alpha: 缩放系数 target_modules: 需要注入 LoRA 的层 local_ranks: 每个客户端的 Rank 分配列表
                config_ori = LoraConfig(base_model_name_or_path=global_model, r=max(local_ranks), lora_alpha=lora_alpha * max(local_ranks), target_modules=lora_target_modules, lora_dropout=lora_dropout, bias="none", task_type="CAUSAL_LM")
            else:
                config = LoraConfig(base_model_name_or_path=global_model, r=lora_r, lora_alpha=lora_alpha, target_modules=lora_target_modules, lora_dropout=lora_dropout, bias="none", task_type="CAUSAL_LM")
                model = get_peft_model(model, config) # 将 LoRA 注入模型
        else:
            config_ori = LoraConfig(base_model_name_or_path=global_model, r=lora_r * num_clients, lora_alpha=lora_alpha * num_clients, target_modules=lora_target_modules, lora_dropout=lora_dropout, bias="none", task_type="CAUSAL_LM")

    if not ddp and torch.cuda.device_count() > 1:
        model.is_parallelizable = True
        model.model_parallel = True

    print("The process of federated instruction-tuning has started..")
    previously_selected_clients_set = set()
    local_dataset_len_dict = dict()
    output_dir = os.path.join(output_dir, str(num_clients))
    acc_list = []

    # --- 联邦学习核心循环 (通信轮数) ---
    for epoch in tqdm(range(num_communication_rounds)):

        print("\nConducting the client selection")
        # 步骤 1: 客户端选择， 默认全选
        selected_clients_set = client_selection(num_clients, client_selection_frac, client_selection_strategy, other_info=epoch)

        # 步骤 2: 选中的客户端进行本地训练
        for client_id in selected_clients_set:
            if full == False:
                # 针对 AdaLora 或 异构(heter) 情况，为每个客户端定制不同的 Peft 模型配置
                if Adalora:
                    config = AdaLoraConfig(r=local_ranks[client_id], lora_alpha=2*local_ranks[client_id], target_modules=lora_target_modules, lora_dropout=lora_dropout, bias="none", task_type="CAUSAL_LM", base_model_name_or_path=global_model)
                    model_client = copy.deepcopy(model)
                    model_client = get_peft_model(model_client, config)
                else:
                    if stacking or heter:
                        # 异构 Rank 分配逻辑
                        config = LoraConfig(r=local_ranks[client_id], lora_alpha=2*local_ranks[client_id], target_modules=lora_target_modules, lora_dropout=lora_dropout, bias="none", task_type="CAUSAL_LM", base_model_name_or_path=global_model)
                        model_client = copy.deepcopy(model)
                        model_client = get_peft_model(model_client, config)
                    else:
                        model_client = model # 同构情况下直接使用全局模型引用
            else:
                # model_client = model
                model_client = model # 全参数微调下每个客户端都使用全局模型的独立副本，避免直接修改全局模型权重

            # 实例化客户端对象
            client = GeneralClient(client_id, model_client, data_path, output_dir)

            print("\nPreparing the local dataset and trainer for Client_{}".format(client_id))
            client.preprare_local_dataset(generate_and_tokenize_prompt, local_val_set_size)
            client.build_local_trainer(tokenizer, local_micro_batch_size, gradient_accumulation_steps, local_num_epochs, local_learning_rate, group_by_length, ddp)

            print("Initiating the local training of Client_{}".format(client_id))
            client.train() # 执行本地 SGD

            # 训练结束，保存本地权重并获取元数据
            print("\nTerminating the local training of Client_{}".format(client_id))
            model_client, local_dataset_len_dict, previously_selected_clients_set, last_client_id = client.terminate_local_training(epoch, local_dataset_len_dict, previously_selected_clients_set)
            del client # 释放内存

        # 步骤 3: 聚合各客户端上传的 LoRA 权重 (FedAvg)
        print("Collecting the weights of clients and performing aggregation")

        # # 1. 聚合前：记录当前模型权重的和
        # if full == False:
        #     # 只针对可训练的 LoRA 参数进行校验，避免基座模型干扰
        #     # 注意：如果此时模型还没加载 LoRA（初次聚合），这个 sum 会是 0 或报错，需要处理
        #     try:
        #         weight_sum_before = sum(p.sum().item() for p in model.parameters() if p.requires_grad)
        #     except:
        #         weight_sum_before = 0.0



        # model: 全局模型对象。在 full=False 时，它是挂载了 LoRA 的基座模型；在 full=True 时是原始 LLM。
        # selected_clients_set: 本轮通信中被选中参与训练的客户端 ID 集合（例如 [1, 3, 5]）。服务器只会去这些客户端的目录下读取权重。
        # output_dir: 实验结果的根目录。服务器会去 output_dir/epoch/client_id/ 下搜寻 adapter_model.bin。
        # epoch: 当前的通信轮次序号。用于定位文件夹路径，确保服务器读取的是“这一轮”刚练出来的模型。
        # local_dataset_len_dict: 一个字典，记录了每个客户端本地拥有的样本数量
        # full: 布尔值，控制聚合模式。
        # True：全参数微调模式，聚合的是整个 LLM 的 state_dict（几十GB，通常在 A800 上跑）。
        # False：PEFT 模式，仅聚合轻量化的 LoRA 层参数（几十MB）。
        # lora_r: 全局定义的标准 Rank（秩）。在同构联邦学习中，所有人都用这个 
        # heter: 是否开启异构模式。如果为 True，说明客户端的 Rank 是不统一的（有的算力强用 $r=16$，有的算力弱用 $r=4$）。
        # local_ranks: 一个列表，存储了所有客户端预设的 Rank 分配（例如 [64, 32, 16...]）。服务器在聚合时会通过 local_ranks[client_id] 知道该客户端权重的精确形状。
        # zero_padding: 零填充标志位。如果开启，服务器会将低 Rank 客户端的小矩阵通过补 0 的方式，“强行”拉伸到与全局最大 Rank 一致，以便进行直接累加。
        model = FedAvg(model, selected_clients_set, output_dir, local_dataset_len_dict, epoch, stacking, lora_r, heter, local_ranks, zero_padding, full)
        
        # 步骤 4: 保存本轮聚合后的全局 LoRA 适配器
        if full == False:
            if stacking:
                config_ori.save_pretrained(os.path.join(output_dir, str(epoch)), torch_dtype=torch.float16, device_map=device_map)
                model = PeftModel.from_pretrained(model, os.path.join(output_dir, str(epoch)))
            else:
                torch.save(model.state_dict(), os.path.join(output_dir, str(epoch), "adapter_model.bin"))
                config.save_pretrained(os.path.join(output_dir, str(epoch)), torch_dtype=torch.float16, device_map=device_map)
        else:
            # 全参数微调下的保存逻辑
            config = AutoConfig.from_pretrained(global_model)
            tokenizer.save_pretrained(os.path.join(output_dir, str(epoch)), torch_dtype=torch.float32, device_map=device_map)
            config.save_pretrained(os.path.join(output_dir, str(epoch)), torch_dtype=torch.float32, device_map=device_map)
            print('save model')

        # # 2. 聚合后：再次记录
        # if full == False:
        #     try:
        #         weight_sum_after = sum(p.sum().item() for p in model.parameters() if p.requires_grad)
        #     except:
        #         weight_sum_after = -1.0 # 异常标识

        # # 3. 判断逻辑
        # print(f"DEBUG: 聚合前权重和: {weight_sum_before}")
        # print(f"DEBUG: 聚合后权重和: {weight_sum_after}")

        # if abs(weight_sum_before - weight_sum_after) < 1e-9:
        #     print("❌ 警告：聚合前后模型参数完全一致！聚合可能未生效。")
        #     print("正在退出程序以节省算力...")
        #     sys.exit() # 退出程序
        # else:
        #     print("✅ 校验通过：模型参数已更新。")
        

        # 步骤 5: 全局评估模型在测试集上的表现
        acc = global_evaluation(model, tokenizer, prompter, dev_data_path)
        print('Acc of Epoch', str(epoch), 'is:', acc)

        # 4.14 测试准确率是否变化
        if len(acc_list) > 1 and acc == acc_list[-1] :
            print("Acc has not changed from the last round, stop training")
            break
        acc_list.append(acc)

        # 如果使用堆叠策略，则在本轮结束前将 LoRA 合并入基座模型
        if stacking:
            model = model.merge_and_unload()
            model.save_pretrained(os.path.join(output_dir, str(epoch) + '/final'), torch_dtype=torch.float32, device_map=device_map)

        # 为了节省磁盘，删除除最后一轮外中间轮次的检查点
        if epoch < (num_communication_rounds - 1):
            rm_dir = os.path.join(output_dir, str(epoch))
            os.system("rm -rf {xxxxx}".format(xxxxx = rm_dir))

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