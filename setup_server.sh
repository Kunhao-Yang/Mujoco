#!/bin/bash
# 服务器环境配置脚本 - MuJoCo + SAC

# 创建虚拟环境
conda create -n rl python=3.10 -y
conda activate rl

# 安装依赖
pip install mujoco gymnasium[mujoco] stable-baselines3 matplotlib wandb

# 验证安装
python -c "import mujoco; import gymnasium; from stable_baselines3 import SAC; print('安装成功!')"
