# MuJoCo 强化学习复现

## 环境

- PyTorch 2.5.1+cu121
- CUDA 12.1
- GPU: Tesla T4 (16GB)
- MuJoCo 3.7.0
- Gymnasium 1.2.3
- Stable-Baselines3 2.8.0

## 文件结构

```
MuJoCo/
├── train.py           # SAC 训练脚本 (SB3)
├── train_ppo.py       # PPO 训练脚本 (SB3)
├── ppo_custom.py      # 自定义 PPO 实现 (学习用)
├── evaluate.py        # 模型评估脚本
├── run_server.sh      # 服务器运行脚本
└── README.md          # 本文件
```

## 快速开始

### 1. 上传代码到服务器

```bash
# 在本地执行
scp -i ~/.ssh/id_ed25519 -r code/MuJoCo/* root@172.19.1.35:/root/MuJoCo/
```

### 2. SSH 到服务器

```bash
ssh -i ~/.ssh/id_ed25519 root@172.19.1.35
cd /root/MuJoCo
```

### 3. 运行训练

**使用 SB3 SAC（推荐）：**
```bash
python3 train.py
```

**使用 SB3 PPO：**
```bash
python3 train_ppo.py
```

**自定义 PPO（学习算法原理）：**
```bash
python3 ppo_custom.py
```

### 4. 评估模型

```bash
python3 evaluate.py
```

## 训练参数调整

### HalfCheetah 参考值

| 算法 | 步数 | 预期奖励 |
|:---|:---|:---|
| SAC | 1M | 800-1200 |
| PPO | 1M | 600-1000 |

### 快速测试

```python
# train.py 中修改
total_timesteps=10000  # 先测试 1 万步
```

## 其他环境

修改 `env_name` 参数：

```python
train_sac(env_name='Hopper-v4')       # 单足跳跃
train_sac(env_name='Walker2d-v4')     # 双足行走
train_sac(env_name='Ant-v4')          # 四足奔跑
train_sac(env_name='Humanoid-v4')     # 双足行走（难）
```

## 可视化

```bash
# 安装 tensorboard
pip install tensorboard --break-system-packages

# 训练时添加回调
# tensorboard --logdir logs/ --host 0.0.0.0 --port 6006
```

## 常见问题

### CUDA 不可用
```bash
python3 -c "import torch; print(torch.cuda.is_available())"
# 应该输出 True
```

### MuJoCo 渲染错误
```bash
# 使用 headless 模式
env = gym.make('HalfCheetah-v4', render_mode=None)
```

### 显存不足
```python
# 减少 batch_size
model = SAC("MlpPolicy", env, batch_size=128)
```
