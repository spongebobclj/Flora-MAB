import os
import fire
import gradio as gr
import torch
import transformers

from peft import (
    PeftModel,
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    prepare_model_for_int8_training,
    set_peft_model_state_dict,
)

from transformers import GenerationConfig, LlamaForCausalLM, LlamaTokenizer, AutoTokenizer
from utils.callbacks import Iteratorize, Stream
from utils.prompter import Prompter

# --- 环境检测：自动选择运行设备 (GPU/Mac M1/CPU) ---
if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

try:
    if torch.backends.mps.is_available():
        device = "mps" # 支持苹果 M 系列芯片
except:
    pass

def main(
    load_8bit: bool = False,         # 是否以 8bit 量化加载（节省显存）
    base_model: str = "",            # 基座模型路径 (如 Llama-7b)
    lora_weights_path: str = "",     # 训练好的 LoRA 权重路径
    lora_config_path: str= "",       # LoRA 配置文件路径
    prompt_template: str = "",       # 提示词模板（如 alpaca）
    server_name: str = "127.0.0.1",
    share_gradio: bool = False,      # 是否生成 Gradio 公网链接
):
    # 基础配置检查
    base_model = base_model or os.environ.get("BASE_MODEL", "")
    assert (base_model), "请指定 --base_model"

    prompter = Prompter(prompt_template)
    tokenizer = LlamaTokenizer.from_pretrained(base_model)
    
    # --- 核心逻辑：加载模型与 LoRA 权重 ---
    if not lora_weights_path.endswith(".bin"):
        # 模式 A：从文件夹加载标准 PEFT 模型
        model = LlamaForCausalLM.from_pretrained(
            base_model,
            load_in_8bit=load_8bit,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        model = PeftModel.from_pretrained(
            model,
            lora_weights_path,
            torch_dtype=torch.float16,
        )
    else:
        # 模式 B：手动加载 .bin 权重文件（常用于联邦学习聚合后的权重）
        model = LlamaForCausalLM.from_pretrained(
            base_model,
            load_in_8bit=True,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        model = prepare_model_for_int8_training(model)
        config = LoraConfig.from_pretrained(lora_config_path)
        lora_weights = torch.load(lora_weights_path)
        model = PeftModel(model, config)
        # 将联邦学习聚合后的权重加载进模型
        set_peft_model_state_dict(model, lora_weights, "default")
        del lora_weights

    # 修正分词器配置（针对特定的 Llama 早期模型 bug）
    model.config.pad_token_id = tokenizer.pad_token_id = 0 
    model.config.bos_token_id = 1
    model.config.eos_token_id = 2

    if not load_8bit:
        model.half() # 转换为半精度

    model.eval() # 设置为评估模式

    # --- 推理逻辑：根据输入生成回复 ---
    def evaluate(
        instruction,
        input=None,
        temperature=0.1,    # 多样性控制：越低回答越稳，越高越随机
        top_p=0.75,         # 核采样
        top_k=40,
        num_beams=4,        # 束搜索：提高回答质量
        max_new_tokens=128, # 生成的最大长度
        stream_output=True, # 是否流式输出（像 ChatGPT 那样逐字蹦出）
        **kwargs,
    ):
        prompt = prompter.generate_prompt(instruction, input)
        inputs = tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(device)
        generation_config = GenerationConfig(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            num_beams=num_beams,
            **kwargs,
        )

        generate_params = {
            "input_ids": input_ids,
            "generation_config": generation_config,
            "return_dict_in_generate": True,
            "output_scores": True,
            "max_new_tokens": max_new_tokens,
        }

        # 流式输出实现逻辑
        if stream_output:
            def generate_with_callback(callback=None, **kwargs):
                kwargs.setdefault("stopping_criteria", transformers.StoppingCriteriaList())
                kwargs["stopping_criteria"].append(Stream(callback_func=callback))
                with torch.no_grad():
                    model.generate(**kwargs)

            def generate_with_streaming(**kwargs):
                return Iteratorize(generate_with_callback, kwargs, callback=None)

            with generate_with_streaming(**generate_params) as generator:
                for output in generator:
                    decoded_output = tokenizer.decode(output)
                    if output[-1] in [tokenizer.eos_token_id]:
                        break
                    yield prompter.get_response(decoded_output)
            return

        # 非流式输出：一次性返回
        with torch.no_grad():
            generation_output = model.generate(
                input_ids=input_ids,
                generation_config=generation_config,
                return_dict_in_generate=True,
                output_scores=True,
                max_new_tokens=max_new_tokens,
            )
        s = generation_output.sequences[0]
        output = tokenizer.decode(s)
        yield prompter.get_response(output)

    # --- UI 界面配置：基于 Gradio ---
    sherpherd_UI = gr.Interface(
        fn=evaluate,
        inputs=[
            gr.components.Textbox(lines=2, label="指令 (Instruction)", placeholder="告诉我关于羊驼的事。"),
            gr.components.Textbox(lines=2, label="额外输入 (Input)", placeholder="无"),
            gr.components.Slider(minimum=0, maximum=1, value=0.1, label="温度 (Temperature)"),
            gr.components.Slider(minimum=0, maximum=1, value=0.75, label="Top p"),
            gr.components.Slider(minimum=0, maximum=100, step=1, value=40, label="Top k"),
            gr.components.Slider(minimum=1, maximum=4, step=1, value=4, label="Beams"),
            gr.components.Slider(minimum=1, maximum=2000, step=1, value=128, label="最大生成 Token 数"),
            gr.components.Checkbox(label="开启流式输出"),
        ],
        outputs=[
            gr.inputs.Textbox(lines=5, label="模型回复 (Output)")
        ],
        title="FederatedGPT-Shepherd",
        description="Shepherd 是一个经过联邦学习微调后的大语言模型。",
    ).queue()

    sherpherd_UI.launch(share=share_gradio)

if __name__ == "__main__":
    fire.Fire(main)