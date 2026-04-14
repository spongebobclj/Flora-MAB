#!/bin/bash
#SBATCH -J FL_TinyLlama_Job
#SBATCH -p gpuA800
#SBATCH --qos=normal
#SBATCH -A a_xmwang
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1          # TinyLlama 只需要 1 块 A800 (甚至更小的显卡)
#SBATCH --cpus-per-task=18     # 相应减少 CPU 分配
#SBATCH --mem=64G             # 内存从 256G 降到 64G 足够
#SBATCH --time=12:00:00       # 训练时间会快很多，建议设短一点
#SBATCH -o logs/tinyllama/tiny_%j.out
#SBATCH -e logs/tinyllama/tiny_%j.err

# ... 前面加载环境的部分保持不变 ..
cd $SLURM_SUBMIT_DIR

module purge
module load anaconda
module load cuda/11.8
source ~/.bashrc
source activate /share/home/202230440230/.conda/envs/chenlinjie-flora

# 强制离线，不联网
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

# 开启张量核心加速
export NCCL_P2P_DISABLE=0
export TORCH_CUDNN_V8_API_ENABLED=1

python -u main.py \
--global_model './models/TinyLlama-1.1B' \
--data_path "./data_wiz" \
--output_dir './FloRA-tiny-wiz-homo/' \
--num_communication_rounds 3 \
--local_num_epochs 1 \
--local_batch_size 128 \
--local_micro_batch_size 16 \
--local_learning_rate 0.0003 \
--stacking True