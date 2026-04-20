"""
SAC (Soft Actor-Critic) 训练脚本 - MuJoCo

SAC 是目前连续控制的主流算法：
- 最大熵强化学习，鼓励探索
- Off-policy，样本效率高
- 自动调整温度参数

适合 MuJoCo 连续控制任务
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env

def train_sac(
    env_name='HalfCheetah-v4',
    total_timesteps=1000000,
    learning_rate=3e-4,
    buffer_size=1000000,
    batch_size=256,
    gamma=0.99,
    train_freq=1,
    gradient_steps=1,
    seed=42,
    eval_freq=10000,
    n_eval_episodes=5
):
    """
    训练 SAC Agent
    """
    print(f"环境：{env_name}")
    print(f"总训练步数：{total_timesteps:,}")
    print("-" * 50)
    
    # 创建向量环境
    env = make_vec_env(env_name, n_envs=1, seed=seed)
    eval_env = gym.make(env_name)
    
    # 创建 SAC 模型
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        buffer_size=buffer_size,
        batch_size=batch_size,
        gamma=gamma,
        train_freq=train_freq,
        gradient_steps=gradient_steps,
        verbose=1,
        seed=seed
    )
    
    # 评估回调
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path='best_model/',
        log_path='logs/',
        eval_freq=eval_freq,
        n_eval_episodes=n_eval_episodes,
        deterministic=True,
        render=False
    )
    
    # 训练
    model.learn(
        total_timesteps=total_timesteps,
        callback=eval_callback,
        progress_bar=True
    )
    
    # 保存最终模型
    model.save('sac_mujoco')
    print("模型已保存")
    
    env.close()
    eval_env.close()
    
    return model


def test_model(model_path='sac_mujoco', env_name='HalfCheetah-v4', n_episodes=5):
    """
    测试训练好的模型
    """
    env = gym.make(env_name)
    model = SAC.load(model_path)
    
    rewards = []
    for episode in range(n_episodes):
        obs, _ = env.reset()
        done = False
        episode_reward = 0
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            
        rewards.append(episode_reward)
        print(f"Episode {episode + 1}: Reward = {episode_reward:.1f}")
    
    env.close()
    
    avg = np.mean(rewards)
    std = np.std(rewards)
    print(f"\n测试结果：{avg:.1f} ± {std:.1f}")
    
    return rewards


def plot_training(log_path='logs/eval_success'):
    """
    绘制训练曲线（如果有日志）
    """
    try:
        import pandas as pd
        data = pd.read_csv(f'{log_path}.csv')
        
        plt.figure(figsize=(10, 5))
        plt.plot(data['timesteps'], data['rollout/ep_rew_mean'])
        plt.xlabel('Timesteps')
        plt.ylabel('Episode Reward')
        plt.title('Training Curve')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('training_curve.png', dpi=150)
        print("训练曲线已保存")
    except:
        print("无法绘制曲线，检查日志文件")


if __name__ == '__main__':
    # 训练
    # 注意：MuJoCo 训练需要较长时间，可以先用小步数测试
    model = train_sac(
        env_name='HalfCheetah-v4',
        total_timesteps=100000,  # 先测试 10 万步
        learning_rate=3e-4,
        buffer_size=1000000,
        batch_size=256,
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,
        seed=42,
        eval_freq=10000,
        n_eval_episodes=3
    )
    
    # 测试
    print("\n" + "=" * 50)
    print("测试训练好的 Agent")
    print("=" * 50)
    test_model(n_episodes=5)
