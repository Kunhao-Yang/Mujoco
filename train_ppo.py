"""
PPO (Proximal Policy Optimization) 训练脚本 - MuJoCo

PPO 是最流行的 on-policy 算法：
- 信任区域约束，训练稳定
- 适用于连续和离散控制
- 实现简单，效果可靠
"""

import os
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback


class TensorboardCallback(BaseCallback):
    """自定义回调，记录额外指标"""
    def __init__(self, verbose=0):
        super().__init__(verbose)
        
    def _on_step(self) -> bool:
        # 可以在这里添加自定义指标
        return True


def train_ppo(
    env_name='HalfCheetah-v4',
    total_timesteps=1000000,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.0,
    vf_coef=0.5,
    max_grad_norm=0.5,
    seed=42,
    verbose=1
):
    """
    训练 PPO Agent
    """
    print(f"环境：{env_name}")
    print(f"总训练步数：{total_timesteps:,}")
    print(f"学习率：{learning_rate}")
    print("-" * 50)
    
    # 创建环境
    env = make_vec_env(env_name, n_envs=1, seed=seed)
    
    # 创建 PPO 模型
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        ent_coef=ent_coef,
        vf_coef=vf_coef,
        max_grad_norm=max_grad_norm,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        verbose=verbose,
        seed=seed
    )
    
    # 训练
    print("开始训练...")
    model.learn(
        total_timesteps=total_timesteps,
        progress_bar=True
    )
    
    # 保存模型
    model.save(f'ppo_{env_name.lower()}')
    print(f"模型已保存：ppo_{env_name.lower()}.zip")
    
    env.close()
    
    return model


def test_model(
    model_path,
    env_name='HalfCheetah-v4',
    n_episodes=10,
    render=False
):
    """
    测试训练好的模型
    """
    env = gym.make(env_name)
    model = PPO.load(model_path, env)
    
    rewards = []
    lengths = []
    
    for episode in range(n_episodes):
        obs, _ = env.reset()
        done = False
        episode_reward = 0
        episode_length = 0
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            episode_length += 1
            
            if render:
                env.render()
            
        rewards.append(episode_reward)
        lengths.append(episode_length)
        
        print(f"Episode {episode + 1}: Reward = {episode_reward:7.1f}, Length = {episode_length}")
    
    env.close()
    
    # 统计
    avg_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    avg_length = np.mean(lengths)
    
    print("\n" + "=" * 50)
    print(f"平均奖励：{avg_reward:.1f} ± {std_reward:.1f}")
    print(f"平均长度：{avg_length:.1f}")
    print("=" * 50)
    
    return rewards, lengths


def compare_algorithms(env_name='HalfCheetah-v4', timesteps=50000):
    """
    比较 PPO 和 SAC 在相同环境下的表现
    """
    from stable_baselines3 import SAC
    
    print(f"比较算法：{env_name}")
    print("=" * 50)
    
    # PPO
    print("\n[1/2] 训练 PPO...")
    env_ppo = make_vec_env(env_name, n_envs=1)
    model_ppo = PPO("MlpPolicy", env_ppo, verbose=0, device='cuda' if torch.cuda.is_available() else 'cpu')
    model_ppo.learn(total_timesteps=timesteps, progress_bar=True)
    
    # SAC
    print("\n[2/2] 训练 SAC...")
    env_sac = make_vec_env(env_name, n_envs=1)
    model_sac = SAC("MlpPolicy", env_sac, verbose=0, device='cuda' if torch.cuda.is_available() else 'cpu')
    model_sac.learn(total_timesteps=timesteps, progress_bar=True)
    
    # 测试
    test_env = gym.make(env_name)
    
    # PPO 测试
    obs, _ = test_env.reset()
    done = False
    reward_ppo = 0
    while not done:
        action, _ = model_ppo.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = test_env.step(action)
        done = terminated or truncated
        reward_ppo += reward
    test_env.close()
    
    # SAC 测试
    test_env = gym.make(env_name)
    obs, _ = test_env.reset()
    done = False
    reward_sac = 0
    while not done:
        action, _ = model_sac.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = test_env.step(action)
        done = terminated or truncated
        reward_sac += reward
    test_env.close()
    
    print("\n" + "=" * 50)
    print(f"PPO 奖励：{reward_ppo:.1f}")
    print(f"SAC 奖励：{reward_sac:.1f}")
    print("=" * 50)


if __name__ == '__main__':
    # 训练 PPO
    model = train_ppo(
        env_name='HalfCheetah-v4',
        total_timesteps=100000,  # 先测试 10 万步
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        seed=42
    )
    
    # 测试
    print("\n测试训练好的 Agent")
    test_model(f'ppo_{model.env.envs[0].spec.id.lower()}.zip', n_episodes=5)
