#!/bin/bash
#SBATCH -J FL_TinyLlama_Job
#SBATCH -p gpuA800
#SBATCH --qos=normal
#SBATCH -A a_xmwang
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1 
#SBATCH --cpus-per-task=18
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH -o logs/tinyllama/tiny_%j.out
#SBATCH -e logs/tinyllama/tiny_%j.err

# 环境加载
module purge
module load anaconda
module load cuda/11.8
source ~/.bashrc
source activate /share/home/202230440230/.conda/envs/chenlinjie-flora

# 切换到工作目录
cd $SLURM_SUBMIT_DIR

# 离线运行确保稳定性
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

# ============ 显卡性能优化变量 ============
# 开启 BF16/TF32 矩阵计算加速
export TORCH_CUDNN_V8_API_ENABLED=1
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1

# 【注意】务必开启 GC，否则 deepcopy 产生的内存碎片会瞬间挤爆显存
export PYTHONGC=1 
# ========================================

# 运行主程序
python -u main.py \
--global_model './models/TinyLlama-1.1B' \
--data_path "./datasets/tatsu-lab/alpaca" \
--output_dir './FloRA-tiny-wiz-homo/' \
--num_communication_rounds 10 \
--local_num_epochs 1 \
--local_batch_size 128 \
--local_micro_batch_size 8 \
--gradient_accumulation_steps 16 \
--local_learning_rate 0.0003 \
--stacking True \
--bf16 True \
--tf32 True \
--max_seq_len 256 \
--evaluation_strategy "no" \
--logging_steps 10 \
--zero_padding True \
--lora_dropout 0.1