#!/bin/bash
# 服务器训练脚本 - 后台运行

# 进入项目目录
cd ~/code/MuJoCo

# 激活环境
conda activate rl

# 后台训练，日志保存到 train.log
nohup python train.py > train.log 2>&1 &

echo "训练已启动，进程 ID: $!"
echo "查看日志：tail -f train.log"
echo "停止训练：kill <进程 ID>"
