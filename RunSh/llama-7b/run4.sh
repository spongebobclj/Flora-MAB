#!/bin/bash
#SBATCH -J FL_LLAMA_Job
#SBATCH -p gpuA800
#SBATCH --qos=normal
#SBATCH -A a_xmwang
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=18
#SBATCH --mem=256G
#SBATCH --time=48:00:00
#SBATCH -o logs/job_%j.out
#SBATCH -e logs/job_%j.err

cd $SLURM_SUBMIT_DIR

module purge
module load anaconda
module load cuda/11.8
source ~/.bashrc
source activate /share/home/202230440230/.conda/envs/chenlinjie-flora

# 强制离线，不联网
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

# 【唯一正确的本地模型路径】
python main.py \
--global_model './models/llama-7b' \
--data_path "./data_wiz" \
--output_dir './ZeroPad-llama7b-wiz-heter/' \
--num_communication_rounds 3 \
--local_num_epochs 1 \
--stacking False \
--heter True \
--zero_padding True