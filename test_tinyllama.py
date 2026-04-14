from transformers import AutoConfig

# 只要能打印出架构信息，说明下载完整且代码能识别
config = AutoConfig.from_pretrained("./models/Tinyllama")
print(config.model_type) # 应该输出 'llama'