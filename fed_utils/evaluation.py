import os
from typing import List
from tqdm import tqdm
import fire
import torch
import datasets
from transformers import GenerationConfig
import json
import csv
from peft import set_peft_model_state_dict
import numpy as np
import random

model_type = 'llama'
datasets.utils.logging.set_verbosity_error()
device_map = "auto"
max_new_token: int = 32
verbose: bool = False

# 设置随机数种子
def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

setup_seed(1)

def global_evaluation(model, tokenizer, prompter, dev_data_path):
    # --- 1. 定义 MMLU 的 57 个学科分类列表 ---
    data_class =  ['abstract_algebra', 'anatomy', 'astronomy', 'business_ethics', 'clinical_knowledge', 'college_biology', 'college_chemistry', 'college_computer_science', 'college_mathematics', 'college_medicine', 'college_physics', 'computer_security', 'conceptual_physics', 'econometrics', 'electrical_engineering', 'elementary_mathematics', 'formal_logic', 'global_facts', 'high_school_biology', 'high_school_chemistry', 'high_school_computer_science', 'high_school_european_history', 'high_school_geography', 'high_school_government_and_politics', 'high_school_macroeconomics', 'high_school_mathematics', 'high_school_microeconomics', 'high_school_physics', 'high_school_psychology', 'high_school_statistics', 'high_school_us_history', 'high_school_world_history', 'human_aging', 'human_sexuality', 'international_law', 'jurisprudence', 'logical_fallacies', 'machine_learning', 'management', 'marketing', 'medical_genetics', 'miscellaneous', 'moral_disputes', 'moral_scenarios', 'nutrition', 'philosophy', 'prehistory', 'professional_accounting', 'professional_law', 'professional_medicine', 'professional_psychology', 'public_relations', 'security_studies', 'sociology', 'us_foreign_policy', 'virology', 'world_religions']
    
    # 初始化三个字典：分别记录每个学科的正确数、总数和准确率
    right_count_dict = dict.fromkeys(data_class, 0)
    total_count_dict = dict.fromkeys(data_class, 0)
    acc_count_dict = dict.fromkeys(data_class, 0)
    
    # 读取验证集/测试集 JSON 文件
    with open(dev_data_path, 'r') as f:
        test_set = json.load(f)
    
    count=0

    # --- 2. 根据模型类型配置推理参数 (GenerationConfig) ---
    if model_type == 'llama':
        sampling = GenerationConfig(
            do_sample=True,             # 开启采样
            temperature=0.2,            # 设置较低温度，保证输出相对稳定
            top_p=0.6,
            top_k=30,
            num_beams=1,
            max_new_tokens=max_new_token,
            early_stopping=True,
        )

    if model_type == 'gpt2':
        sampling = GenerationConfig(
            bos_token_id = 50256,
            eos_token_id = 50256,
            _from_model_config = True,
        )

    # 打印模型当前参数的校验和，用于 Debug，确认聚合后权重是否正确加载
    print(f"DEBUG: 当前模型权重校验和: {sum(p.sum() for p in model.parameters())}")
    
    # 将模型设置为评估模式（关闭 Dropout 等）
    model.eval()

    print(f"TEST1 DEBUG: 当前模型权重校验和: {sum(p.sum() for p in model.parameters())}")
    
    # 禁用梯度计算，节省内存和显存
    with torch.no_grad():
        print(f"TEST2 DEBUG: 当前模型权重校验和: {sum(p.sum() for p in model.parameters())}")
        # 遍历测试集中的每一个样本
        for data_point in tqdm(test_set):
            count +=1
            target = data_point["output"]        # 预期输出答案
            class_test_set = data_point["class"] # 当前题目所属学科
            
            # 从原始 output 字符串中解析出选项索引（如 A）和选项内容
            # 假设格式为 "The answer is: A. Content"
            tgt_ans_idx = target.replace('The answer is: ','').split('. ')[0]
            tgt_ans = target.replace('The answer is: ','').split('. ')[1]

            # 调用 prompter 生成测试用的提示词
            # 将 "The answer is: " 作为引导语输入给模型
            test_prompt = prompter.generate_prompt(
                data_point["instruction"],
                data_point["input"],
                'The answer is: ',
            )

            # 使用自动混合精度进行推理
            with torch.autocast("cuda"):
                # 将文本转化为 Token 并移动到 GPU
                inputs = tokenizer(test_prompt, return_tensors="pt")
                input =inputs["input_ids"].to('cuda')
                
                with torch.no_grad():
                    # 调用模型生成方法
                    generation_output = model.generate(
                        input_ids=input,
                        generation_config=sampling,
                        return_dict_in_generate=True,
                        output_scores=True,
                        max_new_tokens=max_new_token,
                        pad_token_id=tokenizer.eos_token_id
                    )
                
                # 解码模型输出的序列为字符串
                generation_output_decoded = tokenizer.decode(generation_output.sequences[0])
                
                # 根据模板预设的分隔符截取模型生成的回答部分
                split = prompter.template["response_split"]
                ans = generation_output_decoded.split(split)[-1].strip()
                
                # 如果开启 verbose，则打印调试信息
                if verbose:
                    print('-------------------')
                    print(test_prompt)
                    print(tgt_ans)
                    print(tgt_ans_idx)
                    print(ans)
                
                # --- 判断逻辑 ---
                # 检查模型生成的字符串中是否包含正确的选项索引（如 "A."）或者正确的答案文本内容
                if tgt_ans_idx+'.' in ans or tgt_ans in ans:
                    right_count_dict[class_test_set] += 1
                
                # 累加该学科的总题数
                total_count_dict[class_test_set] += 1

        # --- 3. 计算最终得分 ---
        mean_acc = 0.

        # 遍历所有学科，计算各学科准确率
        for key in acc_count_dict.keys():
            # 增加保护逻辑：如果某个学科没有题目，准确率设为 0，防止除以零报错
            if total_count_dict[key] == 0:
                tmp = 0.0
            else:
                tmp = right_count_dict[key] / total_count_dict[key]
            
            mean_acc += tmp
            acc_count_dict[key] = tmp
        
        # 计算所有学科的算术平均值作为最终平均准确率 (Macro-average)
        mean_acc /= len(acc_count_dict.keys())
        
        csv_data = [right_count_dict, total_count_dict, acc_count_dict]

        # 打印各学科详细结果和最终总分
        if verbose:
            print(right_count_dict)
            print('Acc: ', acc_count_dict)
            print()
            print('========== Accuracy ==========')
            print(mean_acc)
            
        return mean_acc

#model = LlamaForCausalLM.from_pretrained(
#model = AutoModelForCausalLM.from_pretrained(
#tokenizer = LlamaTokenizer.from_pretrained('linhvu/decapoda-research-llama-7b-hf')
#tokenizer = AutoTokenizer.from_pretrained('gpt2')
#tokenizer.pad_token_id = tokenizer.eos_token_id
#print(tokenizer.pad_token_id, tokenizer.eos_token_id)
'''tokenizer.pad_token_id = (
    0
)
tokenizer.padding_side = "left"'''
# = Prompter("alpaca")

'''for id in range(1, 10):
    single_weights = torch.load('./lora-shepherd-7b-autolora-1-4/10/0/local_output_{}/'.format(id))
    set_peft_model_state_dict(model_c, single_weights, "default")
    for param_tensor in model_c.state_dict():
        model.state_dict[param_tensor] += model_c.state_dict[param_tensor]

for param_tensor in model.state_dict():
    model.state_dict[param_tensor] = model.state_dict[param_tensor]/10.0'''

'''with open(count_fine_path, "a") as file:
    file.write(str({"dataset_name": data_path.split('/')[-1], "accuracy": score})+'\n')'''