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
        model = GPT2LMHeadModel.from_pretrained(global_model,
            load_in_8bit=False,
            torch_dtype=torch.float32,
            device_map=device_map)
    else:
        # 这一段可以通杀 TinyLlama, Llama, Llama2 和 Gemma
        model = AutoModelForCausalLM.from_pretrained(
            global_model,
            load_in_8bit=False, # 目前不使用 8-bit 量化，以保证聚合时权重的兼容性
            torch_dtype= torch.float32,
            device_map=device_map,
            # token=token # 离线环境下建议去掉 token 参数，或仅在需要时传入
        )
        print(f"first ORIGIN DEBUG: 当前模型权重校验和: {sum(p.sum() for p in model.parameters())}")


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
        if data_path == './data/10':
            full_prompt = prompter.generate_prompt(data_point["instruction"], data_point["context"], data_point["response"])
        elif data_path == './data_wiz/10' or data_path == './data_mix/20':
            full_prompt = prompter.generate_prompt(data_point["instruction"], None, data_point["output"])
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
                config_ori = LoraConfig(base_model_name_or_path=global_model, 
                                        r=max(local_ranks), 
                                        lora_alpha=lora_alpha * max(local_ranks), 
                                        target_modules=lora_target_modules, 
                                        lora_dropout=lora_dropout, 
                                        bias="none", 
                                        task_type="CAUSAL_LM")
            else:
                config = LoraConfig(base_model_name_or_path=global_model, 
                                    r=lora_r, 
                                    lora_alpha=lora_alpha, 
                                    target_modules=lora_target_modules, 
                                    lora_dropout=lora_dropout, 
                                    bias="none", 
                                    task_type="CAUSAL_LM")
                model = get_peft_model(model, config) # 将 LoRA 注入模型
        else:
            config_ori = LoraConfig(base_model_name_or_path=global_model, 
                                    r=lora_r * num_clients, 
                                    lora_alpha=lora_alpha * num_clients, 
                                    target_modules=lora_target_modules, 
                                    lora_dropout=lora_dropout, 
                                    bias="none", 
                                    task_type="CAUSAL_LM")

    if not ddp and torch.cuda.device_count() > 1:
        model.is_parallelizable = True
        model.model_parallel = True

    print("The process of federated instruction-tuning has started..")
    previously_selected_clients_set = set()
    last_client_id = None
    local_dataset_len_dict = dict()
    output_dir = os.path.join(output_dir, str(num_clients))
    
    acc_list = []

    print(f"ORIGIN DEBUG: 当前模型权重校验和: {sum(p.sum() for p in model.parameters())}")

    # --- 联邦学习核心循环 (通信轮数) ---
    for epoch in tqdm(range(num_communication_rounds)):
        print(f"ORIGIN {epoch} DEBUG: 当前模型权重校验和: {sum(p.sum() for p in model.parameters())}")
        print("\nConducting the client selection")
        # 步骤 1: 客户端选择
        selected_clients_set = client_selection(num_clients, client_selection_frac, client_selection_strategy, other_info=epoch)

        # 步骤 2: 选中的客户端进行本地训练
        for client_id in selected_clients_set:
            if full == False:
                if Adalora:
                    config = AdaLoraConfig(
                        r=local_ranks[client_id],
                        lora_alpha=2*local_ranks[client_id],
                        target_modules=lora_target_modules,
                        lora_dropout=lora_dropout,
                        bias="none",
                        task_type="CAUSAL_LM",                      
                        base_model_name_or_path=global_model,
                    )
                    model_client = copy.deepcopy(model)
                    model_client = get_peft_model(model_client, config)
                else:
                    if stacking:
                        if heter:
                            config = LoraConfig(
                            r=local_ranks[client_id],
                            lora_alpha=2*local_ranks[client_id],
                            target_modules=lora_target_modules,
                            lora_dropout=lora_dropout,
                            bias="none",
                            task_type="CAUSAL_LM",
                            base_model_name_or_path=global_model,
                            )
                            model_client = copy.deepcopy(model)
                            model_client = get_peft_model(model_client, config)
                        else:
                            config = LoraConfig(
                            r=lora_r,
                            lora_alpha=lora_alpha,
                            target_modules=lora_target_modules,
                            lora_dropout=lora_dropout,
                            bias="none",
                            task_type="CAUSAL_LM",
                            base_model_name_or_path=global_model,
                            )
                            model_client = copy.deepcopy(model)
                            model_client = get_peft_model(model_client, config)
                    else:
                        if heter:
                            config = LoraConfig(
                            r=local_ranks[client_id],
                            lora_alpha=2*local_ranks[client_id],
                            target_modules=lora_target_modules,
                            lora_dropout=lora_dropout,
                            bias="none",
                            task_type="CAUSAL_LM",
                            base_model_name_or_path=global_model,
                            )
                            model_client = copy.deepcopy(model)
                            model_client = get_peft_model(model_client, config)
                        else:
                            model_client = model
            else:
                model_client = model

            # 实例化客户端对象
            client = GeneralClient(client_id, model_client, data_path, output_dir)

            print("\nPreparing the local dataset and trainer for Client_{}".format(client_id))
            client.preprare_local_dataset(generate_and_tokenize_prompt, local_val_set_size)
            client.build_local_trainer(tokenizer, local_micro_batch_size, gradient_accumulation_steps, local_num_epochs, local_learning_rate, group_by_length, ddp)

            print("Initiating the local training of Client_{}".format(client_id))
            client.initiate_local_training()

            print("Local training starts ... ")
            client.train()

            # 训练结束，保存本地权重并获取元数据
            print("\nTerminating the local training of Client_{}".format(client_id))
            model_client, local_dataset_len_dict, previously_selected_clients_set, last_client_id = client.terminate_local_training(
                epoch, local_dataset_len_dict, previously_selected_clients_set)
            del client # 释放内存

        # 步骤 3: 聚合各客户端上传的 LoRA 权重 (FedAvg)
        print("Collecting the weights of clients and performing aggregation")
        model = FedAvg(model, selected_clients_set, output_dir, local_dataset_len_dict, epoch, stacking, lora_r, heter, local_ranks, zero_padding, full)
        print(f"DEBUG1: 当前模型权重校验和: {sum(p.sum() for p in model.parameters())}")

        # 步骤 4: 保存本轮聚合后的全局 LoRA 适配器
        if full == False:
            if stacking:
                config_ori.save_pretrained(os.path.join(output_dir, str(epoch)),
                                            load_in_8bit=False,
                                            torch_dtype=torch.float16, 
                                            device_map=device_map)
                # 在 model = PeftModel.from_pretrained(...) 之前运行
                save_path = os.path.join(output_dir, str(epoch))
                print(f"--- 路径检查: {save_path} ---")

                # 检查是否存在配置文件和权重文件
                has_config = os.path.exists(os.path.join(save_path, "adapter_config.json"))
                # PEFT 默认保存为 adapter_model.bin 或 adapter_model.safetensors
                has_weights_bin = os.path.exists(os.path.join(save_path, "adapter_model.bin"))
                has_weights_safe = os.path.exists(os.path.join(save_path, "adapter_model.safetensors"))

                print(f"配置文件存在: {has_config}")
                print(f"权重文件(.bin)存在: {has_weights_bin}")
                print(f"权重文件(.safetensors)存在: {has_weights_safe}")

                if not (has_weights_bin or has_weights_safe):
                    print("⚠️ 警告：检测不到权重文件！PeftModel 可能会进入随机初始化模式。")

                # 1. 强行手动读取磁盘上的 bin 文件
                bin_path = os.path.join(save_path, "adapter_model.bin")
                disk_weights = torch.load(bin_path, map_location="cpu")

                # 2. 选一个关键层观察它的“指纹”
                # 请根据你的实际模型结构调整这个 key 名
                test_key = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight"

                if test_key in disk_weights:
                    disk_sum = disk_weights[test_key].sum().item()
                    disk_shape = disk_weights[test_key].shape
                    print(f"📂 磁盘文件指纹: {disk_sum} | 形状: {disk_shape}")
                    
                    # 3. 获取当前内存中模型对应层的指纹
                    # 注意：加载前模型可能已经有了随机初始化的权重
                    model_sum = model.state_dict()[test_key].sum().item()
                    print(f"🧠 内存模型指纹: {model_sum}")
                    
                    if abs(disk_sum - model_sum) < 1e-6:
                        print("✅ 匹配成功：磁盘权重已进入内存。")
                    else:
                        print("❌ 匹配失败：模型运行的是随机权重，没读进去磁盘里的那个！")
                else:
                    print(f"❌ 错误：在 .bin 文件里根本找不到 {test_key}，请检查键名！")
                    # 打印前 5 个键名看看
                    print(f"文件中的前5个键名: {list(disk_weights.keys())[:5]}")

                model = PeftModel.from_pretrained(model, os.path.join(output_dir, str(epoch)))
                print(f"DEBUG2: 当前模型权重校验和: {sum(p.sum() for p in model.parameters())}")
            else:
                torch.save(model.state_dict(), os.path.join(output_dir, str(epoch), "adapter_model.bin"))
                config.save_pretrained(os.path.join(output_dir, str(epoch)),
                                       load_in_8bit=False, 
                                       torch_dtype=torch.float16, 
                                       device_map=device_map)
        else:
            # 全参数微调下的保存逻辑
            config = AutoConfig.from_pretrained(global_model)
            tokenizer.save_pretrained(os.path.join(output_dir, str(epoch)),
                                      load_in_8bit=False, 
                                      torch_dtype=torch.float32, 
                                      device_map=device_map)
            config.save_pretrained(os.path.join(output_dir, str(epoch)),
                                   load_in_8bit=False, 
                                   torch_dtype=torch.float32, 
                                   device_map=device_map)
            print('save model')
        
        # 步骤 5: 全局评估模型在测试集上的表现

        # 4.20 begin
        acc = global_evaluation(model, tokenizer, prompter, dev_data_path)
        print('Acc of Epoch', str(epoch), 'is:', acc)
        acc_list.append(acc)

        import logging

        # 在调用 merge_and_unload 之前执行
        logging.basicConfig(level=logging.INFO)
        logger = logging.getLogger('peft')
        logger.setLevel(logging.DEBUG)
        # 诊断代码
        current_r = model.peft_config['default'].r
        actual_weight_shape = model.base_model.model.model.layers[0].self_attn.q_proj.lora_A['default'].weight.shape
        print(f"DEBUG CHECK: 配置中的 r 是 {current_r}, 实际矩阵形状是 {actual_weight_shape}")

        # 如果使用堆叠策略，则在本轮结束前将 LoRA 合并入基座模型
        if stacking:
            print(f"DEBUG final0: 当前模型权重校验和: {sum(p.sum() for p in model.parameters())}")
            print(f"合并前类型: {type(model)}")
            # 4.20 end
            model = model.merge_and_unload()
            print(f"合并后类型: {type(model)}")
            print(f"DEBUG final: 当前模型权重校验和: {sum(p.sum() for p in model.parameters())}")
            model.save_pretrained(os.path.join(output_dir, str(epoch) + '/final'), torch_dtype=torch.float32, device_map=device_map)
            print(f"DEBUG final2: 当前模型权重校验和: {sum(p.sum() for p in model.parameters())}")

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