from peft import (
    set_peft_model_state_dict,
)
import torch
import os
from torch.nn.functional import normalize
from torch.nn import ZeroPad2d

def FedAvg(model, selected_clients_set, output_dir, local_dataset_len_dict, epoch, stacking, lora_r, heter, local_ranks, zero_padding, full):
    # 权重计算，根据客户端样本量占总样本量的比例，生成一个归一化的权重数组
    weights_array = normalize(
        torch.tensor([local_dataset_len_dict[client_id] for client_id in selected_clients_set],
                     dtype=torch.float32),
        p=1, dim=0)

    print("Weights:", weights_array)
    for k, client_id in enumerate(selected_clients_set):
        single_output_dir = os.path.join(output_dir, str(epoch), "local_output_{}".format(client_id),
                                         "pytorch_model.bin")
        single_weights = torch.load(single_output_dir, map_location = 'cpu')
        #print(single_weights)
        #print("y")
        x = 0
        # 全参数微调模式
        if full:
            if k == 0:
                weighted_single_weights = single_weights
                for key in weighted_single_weights.keys():
                    weighted_single_weights[key] = weighted_single_weights[key] * (weights_array[k])
            else:
                for key in single_weights.keys():
                    weighted_single_weights[key] += single_weights[key] * (weights_array[k])
        # lora微调模式
        else:
            # 矩阵堆叠模式
            if stacking:
                # zero_padding模式，对齐最大的rank，进行零填充
                if zero_padding:
                    max_lora = max(local_ranks)
                    if k == 0:
                        weighted_single_weights = single_weights
                        for key in weighted_single_weights.keys():
                            if len(single_weights[key].shape) > 0 and single_weights[key].shape[0] == local_ranks[client_id]:
                                pad = ZeroPad2d(padding=(0, 0, 0, max_lora-local_ranks[client_id]))
                                weighted_single_weights[key] = pad(weighted_single_weights[key]) * (weights_array[k])
                            elif len(single_weights[key].shape) > 1 and single_weights[key].shape[1] == local_ranks[client_id]:
                                pad = ZeroPad2d(padding=(0, max_lora-local_ranks[client_id], 0, 0))
                                weighted_single_weights[key] = pad(weighted_single_weights[key]) * (weights_array[k])
                    else:
                        for key in single_weights.keys():
                            #print(single_weights[key].shape)
                            if len(single_weights[key].shape) > 0 and single_weights[key].shape[0] == local_ranks[client_id]:
                                pad = ZeroPad2d(padding=(0, 0, 0, max_lora-local_ranks[client_id]))
                                single_weights[key] = pad(single_weights[key]) * (weights_array[k])
                                weighted_single_weights[key] += single_weights[key]
                            elif len(single_weights[key].shape) > 1 and single_weights[key].shape[1] == local_ranks[client_id]:
                                pad = ZeroPad2d(padding=(0, max_lora-local_ranks[client_id], 0, 0))
                                single_weights[key] = pad(single_weights[key]) * (weights_array[k])
                                #print(single_weights[key][255,32])
                                weighted_single_weights[key] += single_weights[key]       
                # 如果不开启zero_padding，做矩阵直接拼接
                else:
                    if k == 0:
                        weighted_single_weights = single_weights
                        for key in weighted_single_weights.keys():
                            #weighted_single_weights[key] = weighted_single_weights[key] * (weights_array[k])
                            #print(weighted_single_weights[key].shape)
                            if heter:
                                x += 1
                                if weighted_single_weights[key].shape[0] == local_ranks[client_id]:
                                    weighted_single_weights[key] = weighted_single_weights[key] * (weights_array[k] * 1)
                            else:
                                if weighted_single_weights[key].shape[0] == lora_r:
                                    weighted_single_weights[key] = weighted_single_weights[key] * (weights_array[k] * 1)

                    else:
                        for key in single_weights.keys():
                            if heter:
                                x += 1
                                if len(single_weights[key].shape) > 0 and single_weights[key].shape[0] == local_ranks[client_id]:
                                    new = [weighted_single_weights[key], single_weights[key] * (weights_array[k]) * 1]
                                    weighted_single_weights[key] = torch.cat(new, dim=0)
                            else:
                                if len(single_weights[key].shape) > 0 and single_weights[key].shape[0] == lora_r:
                                    new = [weighted_single_weights[key], single_weights[key] * (weights_array[k]) * 1]
                                    weighted_single_weights[key] = torch.cat(new, dim=0)
                            
                            if heter:
                                if len(single_weights[key].shape) > 1 and single_weights[key].shape[1] == local_ranks[client_id]:
                                    new = [weighted_single_weights[key], single_weights[key]]#  * (weights_array[k])]
                                    weighted_single_weights[key] = torch.cat(new, dim=1)
                            else:
                                # 增加 len(...) > 1 的判断，过滤掉一维张量（如 bias）
                                if len(single_weights[key].shape) > 1 and single_weights[key].shape[1] == lora_r:
                                    new = [weighted_single_weights[key], single_weights[key]]#  * (weights_array[k])]
                                    weighted_single_weights[key] = torch.cat(new, dim=1)
            # 默认模式，直接加权平均
            else:
                if zero_padding:
                    max_lora = max(local_ranks)
                    if k == 0:
                        weighted_single_weights = single_weights
                        for key in weighted_single_weights.keys():
                            if len(single_weights[key].shape) > 0 and single_weights[key].shape[0] == local_ranks[client_id]:
                                pad = ZeroPad2d(padding=(0, 0, 0, max_lora-local_ranks[client_id]))
                                weighted_single_weights[key] = pad(weighted_single_weights[key]) * (weights_array[k])
                            elif len(single_weights[key].shape) > 1 and single_weights[key].shape[1] == local_ranks[client_id]:
                                pad = ZeroPad2d(padding=(0, max_lora-local_ranks[client_id], 0, 0))
                                weighted_single_weights[key] = pad(weighted_single_weights[key]) * (weights_array[k])
                    else:
                        for key in single_weights.keys():
                            #print(single_weights[key].shape)
                            if len(single_weights[key].shape) > 0 and single_weights[key].shape[0] == local_ranks[client_id]:
                                pad = ZeroPad2d(padding=(0, 0, 0, max_lora-local_ranks[client_id]))
                                single_weights[key] = pad(single_weights[key]) * (weights_array[k])
                                weighted_single_weights[key] += single_weights[key]
                            elif len(single_weights[key].shape) > 1 and single_weights[key].shape[1] == local_ranks[client_id]:
                                pad = ZeroPad2d(padding=(0, max_lora-local_ranks[client_id], 0, 0))
                                single_weights[key] = pad(single_weights[key]) * (weights_array[k])
                                #print(single_weights[key][255,32])
                                weighted_single_weights[key] += single_weights[key]
                else:
                    if k == 0:
                        weighted_single_weights = {key: single_weights[key] * (weights_array[k]) for key in
                                            single_weights.keys()}
                    else:
                        weighted_single_weights = {key: weighted_single_weights[key] + single_weights[key] * (weights_array[k])
                                            for key in
                                            single_weights.keys()}

    if stacking:
        torch.save(weighted_single_weights, os.path.join(output_dir, str(epoch), "adapter_model.bin"))
        return model
    elif full:
        torch.save(weighted_single_weights, os.path.join(output_dir, str(epoch), "pytorch_model.bin"))
        model.load_state_dict(weighted_single_weights)
        return model
    else:
        set_peft_model_state_dict(model, weighted_single_weights, "default")
        return model

        # if stacking:
        #     # 1. 保存到硬盘（用于持久化）
        #     torch.save(weighted_single_weights, os.path.join(output_dir, str(epoch), "adapter_model.bin"))
        #     # 2. 核心修复：必须将聚合后的权重装载进内存中的 model 对象
        #     print(f"DEBUG: model 类型是 {type(model)}")
        #     set_peft_model_state_dict(model, weighted_single_weights, "default") 
        #     return model
        # elif full:
        #     torch.save(weighted_single_weights, os.path.join(output_dir, str(epoch), "pytorch_model.bin"))
        #     model.load_state_dict(weighted_single_weights)
        #     return model
        # else:
        #     set_peft_model_state_dict(model, weighted_single_weights, "default")
        #     return model
        # ================= model_aggregation.py 修改部分 =================

    #     # 1. 无论什么模式，先保存聚合后的权重
    #     save_name = "pytorch_model.bin" if full else "adapter_model.bin"
    #     print(f"Saving aggregated weights to {save_name} for epoch {epoch}...")
    #     save_path = os.path.join(output_dir, str(epoch), save_name)
    #     torch.save(weighted_single_weights, save_path)

    #     # 2. 根据模型类型决定如何更新内存中的模型
    #     if full:
    #         model.load_state_dict(weighted_single_weights)
    #     elif stacking:
    #         # --- 重要：如果是 Stacking 模式，跳过内存加载 ---
    #         # 原因：你的 main.py 第 225 行会通过 PeftModel.from_pretrained(model, ...) 
    #         # 重新将 model 包装并加载这个 adapter_model.bin。
    #         # 在这里加载会因为模型类型不对而报错。
    #         pass 
    #     else:
    #         # --- 只有在普通的同构 LoRA 模式下（model 已经是 PeftModel），才使用此函数 ---
    #         from peft import PeftModel
    #         if isinstance(model, PeftModel):
    #             set_peft_model_state_dict(model, weighted_single_weights, "default")
    #         else:
    #             # 如果不是 PeftModel 但又不是 stacking/full，说明 main.py 初始化有问题
    #             # 此时 fallback 到保存文件，依赖 main.py 的后续处理
    #             pass

    # return model