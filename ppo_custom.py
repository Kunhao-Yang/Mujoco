"""
自定义 PPO 实现 - 用于理解算法原理

参考：https://arxiv.org/abs/1707.06347
"""

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal
from torch.optim import Adam


class ActorCritic(nn.Module):
    """Actor-Critic 网络"""
    
    def __init__(self, state_dim, action_dim, action_std=0.5):
        super(ActorCritic, self).__init__()
        
        # Actor: 策略网络
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim)
        )
        
        # 动作标准差（可学习）
        self.action_std = nn.Parameter(torch.ones(1) * action_std)
        
        # Critic: 价值网络
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
    
    def forward(self, state):
        action_mean = self.actor(state)
        action_std = self.action_std.expand_as(action_mean)
        value = self.critic(state)
        return action_mean, action_std, value
    
    def select_action(self, state, deterministic=False):
        state = torch.FloatTensor(state).unsqueeze(0)
        action_mean, action_std, _ = self.forward(state)
        
        if deterministic:
            return action_mean.detach().numpy()[0]
        
        dist = Normal(action_mean, action_std)
        action = dist.sample()
        return action.detach().numpy()[0]
    
    def evaluate(self, state, action):
        state = torch.FloatTensor(state)
        action_mean, action_std, value = self.forward(state)
        
        dist = Normal(action_mean, action_std)
        log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)
        
        return log_prob, entropy, value


class PPO:
    """PPO 算法实现"""
    
    def __init__(
        self,
        state_dim,
        action_dim,
        lr=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        ent_coef=0.01,
        c1_coef=0.5,
        max_grad_norm=0.5,
        device='cpu'
    ):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.ent_coef = ent_coef
        self.c1_coef = c1_coef
        self.max_grad_norm = max_grad_norm
        self.device = device
        
        self.model = ActorCritic(state_dim, action_dim).to(device)
        self.optimizer = Adam(self.model.parameters(), lr=lr)
    
    def compute_gae(self, rewards, values, dones, next_value):
        """计算 GAE 优势函数"""
        advantages = []
        gae = 0
        
        values = values + [next_value]
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * values[t + 1] * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages.insert(0, gae)
        
        returns = [a + v for a, v in zip(advantages, values[:-1])]
        return advantages, returns
    
    def update(self, states, actions, old_log_probs, returns, advantages, n_epochs=10):
        """更新策略"""
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.FloatTensor(actions).to(self.device)
        old_log_probs = torch.FloatTensor(old_log_probs).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        advantages = torch.FloatTensor(advantages).to(self.device)
        
        for epoch in range(n_epochs):
            log_probs, entropy, values = self.model.evaluate(states, actions)
            
            # 重要性采样比率
            ratio = torch.exp(log_probs - old_log_probs)
            
            # 裁剪目标
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()
            
            # 价值损失
            value_loss = nn.MSELoss()(values.squeeze(), returns)
            
            # 熵奖励
            entropy_loss = -entropy.mean()
            
            # 总损失
            loss = policy_loss + self.c1_coef * value_loss + self.ent_coef * entropy_loss
            
            # 优化
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            self.optimizer.step()
        
        return loss.item()
    
    def save(self, path):
        torch.save(self.model.state_dict(), path)
    
    def load(self, path):
        self.model.load_state_dict(torch.load(path))


def collect_rollout(env, model, n_steps=2048):
    """收集一个 rollout"""
    states, actions, rewards, dones, log_probs = [], [], [], [], []
    
    state, _ = env.reset()
    done = False
    
    for _ in range(n_steps):
        action = model.select_action(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        
        # 计算 log_prob
        state_t = torch.FloatTensor(state).unsqueeze(0)
        action_t = torch.FloatTensor(action).unsqueeze(0)
        _, _, _ = model.model(state_t)
        dist = Normal(model.model.actor(state_t), model.model.action_std)
        log_prob = dist.log_prob(action_t).sum().item()
        
        states.append(state)
        actions.append(action)
        rewards.append(reward)
        dones.append(done)
        log_probs.append(log_prob)
        
        state = next_state
        if done:
            state, _ = env.reset()
    
    return states, actions, rewards, dones, log_probs


def train_ppo_custom(
    env_name='HalfCheetah-v4',
    total_timesteps=100000,
    n_steps=2048,
    n_epochs=10,
    lr=3e-4,
    gamma=0.99,
    gae_lambda=0.95,
    clip_eps=0.2,
    ent_coef=0.01,
    device='cuda' if torch.cuda.is_available() else 'cpu'
):
    """训练自定义 PPO"""
    env = gym.make(env_name)
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    
    ppo = PPO(
        state_dim, action_dim,
        lr=lr, gamma=gamma, gae_lambda=gae_lambda,
        clip_eps=clip_eps, ent_coef=ent_coef,
        device=device
    )
    
    print(f"环境：{env_name}")
    print(f"状态维度：{state_dim}, 动作维度：{action_dim}")
    print(f"总步数：{total_timesteps:,}, 每轮步数：{n_steps}")
    print("-" * 50)
    
    timestep = 0
    episode_rewards = []
    
    while timestep < total_timesteps:
        # 收集 rollout
        states, actions, rewards, dones, log_probs = collect_rollout(env, ppo, n_steps)
        
        # 计算 GAE
        with torch.no_grad():
            next_state = torch.FloatTensor([states[-1]]).to(device)
            _, _, next_value = ppo.model(next_state)
            next_value = next_value.item()
        
        advantages, returns = ppo.compute_gae(rewards, [], dones, next_value)
        
        # 更新
        loss = ppo.update(states, actions, log_probs, returns, advantages, n_epochs)
        
        timestep += n_steps
        
        # 记录
        if len(rewards) > 0:
            episode_rewards.append(np.sum(rewards))
        
        if timestep % 10000 == 0:
            avg_reward = np.mean(episode_rewards[-10:]) if len(episode_rewards) >= 10 else np.mean(episode_rewards)
            print(f"步数 {timestep:6d}/{total_timesteps:,} | 平均奖励：{avg_reward:8.1f} | 损失：{loss:.4f}")
    
    # 保存
    ppo.save('ppo_custom_mujoco.pth')
    print("模型已保存")
    
    env.close()
    return ppo


if __name__ == '__main__':
    ppo = train_ppo_custom(
        env_name='HalfCheetah-v4',
        total_timesteps=50000,
        n_steps=2048,
        n_epochs=10
    )
