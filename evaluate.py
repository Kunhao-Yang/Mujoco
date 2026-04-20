"""
评估训练好的模型
"""

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC, PPO
import matplotlib.pyplot as plt


def evaluate_sb3(
    model_path,
    model_class='SAC',
    env_name='HalfCheetah-v4',
    n_episodes=10,
    render=False,
    save_video=False
):
    """
    评估 SB3 训练的模型
    """
    # 加载模型
    if model_class == 'SAC':
        model = SAC.load(model_path)
    elif model_class == 'PPO':
        model = PPO.load(model_path)
    else:
        raise ValueError(f"Unknown model class: {model_class}")
    
    # 创建环境
    if save_video:
        env = gym.make(env_name, render_mode='rgb_array')
    else:
        env = gym.make(env_name)
    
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
    print("\n" + "=" * 50)
    print(f"平均奖励：{np.mean(rewards):.1f} ± {np.std(rewards):.1f}")
    print(f"平均长度：{np.mean(lengths):.1f}")
    print(f"最大奖励：{np.max(rewards):.1f}")
    print(f"最小奖励：{np.min(rewards):.1f}")
    print("=" * 50)
    
    return rewards, lengths


def evaluate_custom_ppo(
    model_path,
    env_name='HalfCheetah-v4',
    n_episodes=10,
    device='cuda' if torch.cuda.is_available() else 'cpu'
):
    """
    评估自定义 PPO 模型
    """
    from ppo_custom import ActorCritic
    
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    
    model = ActorCritic(state_dim, action_dim)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    rewards = []
    
    for episode in range(n_episodes):
        obs, _ = env.reset()
        done = False
        episode_reward = 0
        
        while not done:
            with torch.no_grad():
                state = torch.FloatTensor([obs]).to(device)
                action = model.select_action(state, deterministic=True)
            
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
        
        rewards.append(episode_reward)
        print(f"Episode {episode + 1}: Reward = {episode_reward:7.1f}")
    
    env.close()
    
    print("\n" + "=" * 50)
    print(f"平均奖励：{np.mean(rewards):.1f} ± {np.std(rewards):.1f}")
    print("=" * 50)
    
    return rewards


def plot_rewards(rewards_list, labels, save_path='rewards_comparison.png'):
    """
    绘制多个实验的奖励曲线
    """
    plt.figure(figsize=(10, 6))
    
    for rewards, label in zip(rewards_list, labels):
        # 移动平均
        window = 5
        if len(rewards) >= window:
            smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
        else:
            smoothed = rewards
        plt.plot(smoothed, label=label)
    
    plt.xlabel('Episode')
    plt.ylabel('Episode Reward')
    plt.title('Reward Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"曲线已保存：{save_path}")


if __name__ == '__main__':
    # 评估 SB3 模型
    print("评估 SAC 模型")
    evaluate_sb3('sac_mujoco.zip', 'SAC', 'HalfCheetah-v4', n_episodes=5)
    
    # 评估自定义 PPO
    # evaluate_custom_ppo('ppo_custom_mujoco.pth', 'HalfCheetah-v4')
