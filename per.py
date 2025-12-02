import gymnasium as gym
import numpy as np
from collections import deque
import matplotlib

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import random
import math
import os
import re
import json
import time
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation
import ale_py

# --- CNN_DQN (保持不變) ---
class CNN_DQN(nn.Module):
    def __init__(self, input_shape, num_actions):
        super(CNN_DQN, self).__init__()
        self.input_channels = input_shape[0]
        self.conv_layers = nn.Sequential(
            nn.Conv2d(self.input_channels, 32, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU()
        )
        with torch.no_grad():
            dummy_input = torch.zeros(1, *input_shape)
            conv_output_size = self.conv_layers(dummy_input).view(1, -1).size(1)
            
        self.fc_layers = nn.Sequential(
            nn.Linear(conv_output_size, 512), nn.ReLU(),
            nn.Linear(512, num_actions)
        )
        print(f"DQN Input Shape: {input_shape}, Actions: {num_actions}")

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x

# =============================
# Prioritized Replay Buffer (標準 PER 版本)
# =============================
class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha=0.4, beta=0.6):
        self.capacity = capacity
        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float64) 
        self.alpha = alpha
        self.beta = beta
        self.position = 0
        self.size = 0

    def push(self, transition, td_error):
        priority = abs(td_error) + 1e-6
        max_prio = self.priorities.max() if self.size > 0 else 1.0

        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self.position] = transition
        
        self.priorities[self.position] = max_prio
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        if self.size == 0:
            return [], [], torch.tensor([])
            
        scaled_priorities = self.priorities[:self.size] ** self.alpha
        probs = scaled_priorities / np.sum(scaled_priorities)
        
        if np.isnan(probs).any():
            probs = np.ones(self.size) / self.size

        indices = np.random.choice(self.size, batch_size, p=probs)
        samples = [self.buffer[i] for i in indices]
        
        total = self.size
        weights = (total * probs[indices]) ** (-self.beta)
        weights /= weights.max()
        
        return samples, indices, torch.tensor(weights, dtype=torch.float32)

    def update_priorities(self, indices, td_errors):
        for i, td in zip(indices, td_errors):
            self.priorities[i] = abs(td) + 1e-6

    def __len__(self):
        return self.size

# --- DDQN Agent with PER (標準 PER 版本) ---
class DDQNAgent:
    def __init__(self, env, state_shape, 
                 buffer_capacity, batch_size,
                 gamma, eps_start, eps_end, eps_decay, lr,
                 alpha=0.6, beta=0.4):
        self.env = env
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Agent using device: {self.device}")
        
        self.state_shape = state_shape
        self.num_actions = env.action_space.n
        
        self.policy_net = CNN_DQN(self.state_shape, self.num_actions).to(self.device)
        self.target_net = CNN_DQN(self.state_shape, self.num_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.replay_buffer = PrioritizedReplayBuffer(buffer_capacity, alpha, beta)
        self.batch_size = batch_size
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.steps_done = 0
        
    @property
    def current_epsilon(self):
        return self.eps_end + (self.eps_start - self.eps_end) * math.exp(-1. * self.steps_done / self.eps_decay)

    def select_action(self, state_np):
        self.steps_done += 1
        if random.random() > self.current_epsilon:
            with torch.no_grad():
                state_tensor = torch.from_numpy(state_np).unsqueeze(0).float().to(self.device)
                q_values = self.policy_net(state_tensor)
                return q_values.max(1)[1].item()
        else:
            return self.env.action_space.sample()

    def store_experience(self, state_np, action, reward, next_state_np, done):
        state_tensor = torch.from_numpy(state_np).unsqueeze(0).float().to(self.device)
        next_state_tensor = torch.from_numpy(next_state_np).unsqueeze(0).float().to(self.device)

        with torch.no_grad():
            q_sa = self.policy_net(state_tensor)[0, action].item()
            next_actions_for_target = self.policy_net(next_state_tensor).argmax(dim=1, keepdim=True)
            next_q_value = self.target_net(next_state_tensor).gather(1, next_actions_for_target).item()
            td_target = reward + (1 - done) * self.gamma * next_q_value
            td_error = td_target - q_sa

        transition = (state_np, action, reward, next_state_np, done)
        self.replay_buffer.push(transition, td_error)
        
    def train(self):
        if len(self.replay_buffer) < self.batch_size:
            return

        batch_transitions, indices, weights = self.replay_buffer.sample(self.batch_size)
        states_np, actions, rewards, next_states_np, dones = zip(*batch_transitions)

        states = torch.from_numpy(np.array(states_np)).float().to(self.device)
        next_states = torch.from_numpy(np.array(next_states_np)).float().to(self.device)
        actions = torch.tensor(actions, dtype=torch.long).unsqueeze(1).to(self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1).to(self.device)
        dones = torch.tensor(dones, dtype=torch.float32).unsqueeze(1).to(self.device)
        weights = weights.unsqueeze(1).to(self.device)

        q_values = self.policy_net(states).gather(1, actions)
        next_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)
        next_q_values = self.target_net(next_states).gather(1, next_actions)
        td_target = rewards + (1 - dones) * self.gamma * next_q_values
        td_error_batch = td_target - q_values
        loss = (weights * td_error_batch.pow(2)).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        td_errors_for_update = td_error_batch.detach().squeeze().tolist()
        self.replay_buffer.update_priorities(indices, td_errors_for_update)

    def update_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

# --- PongTerminationWrapper (保持不變) ---
class PongTerminationWrapper(gym.Wrapper):
    def __init__(self, env, max_score=3, max_steps=2000):
        super().__init__(env)
        self.max_score = max_score
        self.max_steps = max_steps
        self.player_score = 0
        self.opponent_score = 0
        self.current_step = 0
        print(f"PongTerminationWrapper 已啟用：最大分數={self.max_score}, 最大步數={self.max_steps}")

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.player_score = 0
        self.opponent_score = 0
        self.current_step = 0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.current_step += 1
        if reward == 1.0: self.player_score += 1
        elif reward == -1.0: self.opponent_score += 1
        if self.max_score is not None and (self.player_score >= self.max_score or self.opponent_score >= self.max_score):
            terminated = True
        if self.max_steps is not None and self.current_step >= self.max_steps:
            truncated = True
        return obs, reward, terminated, truncated, info

# --- 輔助函式與類別 ---
def sanitize_filename(name): return re.sub(r'[\\/*?:"<>|]', "_", name)

def save_experiment_results(mean_scores, std_scores, filename_prefix="experiment"):
    result = {"mean": mean_scores.tolist(), "std": std_scores.tolist()}
    output_dir = "experiment_results_ddqn_standard_per" 
    os.makedirs(output_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = f"{output_dir}/{filename_prefix}_{timestamp}.json"
    with open(filename, "w") as f: json.dump(result, f, indent=2)
    print(f"✅ 實驗結果已儲存至: {filename}")
    return output_dir, f"{filename_prefix}_{timestamp}"

def plot_avg_rewards(avg_rewards_list, exp_name):
    plt.figure(1, figsize=(10, 5)); plt.clf()
    plt.title(f"Training... ({exp_name})"); plt.xlabel("Episode Block (x10)"); plt.ylabel("Average Reward")
    x_ticks = [(i + 1) * 10 for i in range(len(avg_rewards_list))]
    plt.plot(x_ticks, avg_rewards_list, marker='o', linestyle='-'); plt.grid(True);
    plt.show(block=False); plt.pause(0.1)

# --- 核心實驗函式 ---
def run_per_ddqn_experiment(exp_name, averaging_window=10):
    print(f"--- Starting Experiment: {exp_name} ---")
    plt.ion()

    TOTAL_TIMESTEPS = 20000000; GAMMA = 0.99
    EPS_START = 1.0; EPS_END = 0.05; EPS_DECAY = 100000
    TARGET_UPDATE_FREQ = 2000; LEARNING_STARTS = 10000; TRAIN_EVERY = 4
    PER_ALPHA = 0.6; PER_BETA = 0.4

    env = gym.make("ALE/Pong-v5")
    env = AtariPreprocessing(env, grayscale_obs=True, scale_obs=True, frame_skip=1)
    env = PongTerminationWrapper(env, max_score=10, max_steps=1500)
    env = FrameStackObservation(env, 4)

    agent = DDQNAgent(
        env, state_shape=(4, 84, 84), buffer_capacity=BUFFER_CAPACITY, batch_size=BATCH_SIZE, lr=LEARNING_RATE,
        gamma=GAMMA, eps_start=EPS_START, eps_end=EPS_END, eps_decay=EPS_DECAY, alpha=PER_ALPHA, beta=PER_BETA
    )
    
    episode_rewards, rewards_batch, avg_rewards_for_plot = [], [], []
    total_steps = 0; episode_num = 0
    state, info = env.reset()
    episode_reward = 0.0
    
    for step in range(1, TOTAL_TIMESTEPS + 1):
        total_steps = step
        state_np = np.array(state, dtype=np.float32)
        action = agent.select_action(state_np)
        next_state, reward, terminated, truncated, info = env.step(action)
        if reward!= 0:
            ra = env.action_space.sample()
            for _ in range(7):
                next_state, _, _, _, info = env.step(ra)
        done = terminated or truncated
        next_state_np = np.array(next_state, dtype=np.float32)
        agent.store_experience(state_np, action, reward, next_state_np, done)
        
        if total_steps >= LEARNING_STARTS and total_steps % TRAIN_EVERY == 0:
            agent.train()

        state = next_state
        episode_reward += reward
        
        if total_steps > LEARNING_STARTS and total_steps % TARGET_UPDATE_FREQ == 0:
            agent.update_target_network()
           
        if done:
            episode_num += 1
            episode_rewards.append(episode_reward)
            rewards_batch.append(episode_reward)
            
            if episode_num % averaging_window == 0:
                avg_reward_N_eps = np.mean(rewards_batch)
                avg_rewards_for_plot.append(avg_reward_N_eps)
                rewards_batch = []
                print(f"Run: {exp_name} | Epi: {episode_num} | Steps: {total_steps} | "
                      f"Avg Rew (last {averaging_window}): {avg_reward_N_eps:.2f} | EPS: {agent.current_epsilon:.4f}")
                plot_avg_rewards(avg_rewards_for_plot, exp_name)
            
            if episode_num == 2000:
                print(f"達到最大訓練回合數 {episode_num}, 提前結束。")
                break
            
            state, info = env.reset()
            episode_reward = 0.0
    
    if rewards_batch:
        avg_reward_N_eps = np.mean(rewards_batch)
        avg_rewards_for_plot.append(avg_reward_N_eps)
        print(f"Run: {exp_name} | Epi: {episode_num} | Steps: {total_steps} | "
              f"Avg Rew (last {len(rewards_batch)}): {avg_reward_N_eps:.2f} | EPS: {agent.current_epsilon:.4f}")
        plot_avg_rewards(avg_rewards_for_plot, exp_name)

    env.close()
    plt.ioff()
    return avg_rewards_for_plot

# --- 主程式 ---
if __name__ == "__main__":
    EXPERIMENT_NAME = "Pong_DDQN_Standard_PER" 
    NUM_RUNS = 4
    AVERAGING_WINDOW = 10
    BUFFER_CAPACITY = 20000
    BATCH_SIZE = 64
    LEARNING_RATE = 1e-4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_runs_scores = []
    safe_exp_name = sanitize_filename(EXPERIMENT_NAME)

    for i in range(NUM_RUNS):
        run_name = f"{EXPERIMENT_NAME}_Run_{i + 1}"
        scores_for_one_run = run_per_ddqn_experiment(run_name, AVERAGING_WINDOW)
        all_runs_scores.append(scores_for_one_run)
    
    print(f"\n{'='*20} 所有 {NUM_RUNS} 次實驗運行完畢，正在處理結果... {'='*20}")
    
    min_len = min(len(scores) for scores in all_runs_scores if scores)
    if min_len > 0:
        aligned_scores = np.array([scores[:min_len] for scores in all_runs_scores])
        mean_scores, std_scores = np.mean(aligned_scores, axis=0), np.std(aligned_scores, axis=0)
        
        output_dir, file_basename = save_experiment_results(mean_scores, std_scores, filename_prefix=safe_exp_name)
        
        episodes_axis = np.arange(1, min_len + 1) * AVERAGING_WINDOW
        plt.figure(figsize=(12, 7))
        plt.plot(episodes_axis, mean_scores, label=f'Mean Score (over {NUM_RUNS} runs)', color='blue')
        plt.fill_between(episodes_axis, mean_scores - std_scores, mean_scores + std_scores, color='blue', alpha=0.2, label='±1 Std Dev')
        plt.title(f"Standard DDQN+PER Performance on Pong\n({EXPERIMENT_NAME})")
        plt.xlabel("Episode"); plt.ylabel(f"Avg Score per {AVERAGING_WINDOW} Episodes")
        plt.legend(); plt.grid(True); plt.tight_layout()
        
        plot_filename = f"{output_dir}/{file_basename}_plot.png"
        plt.savefig(plot_filename)
        print(f"✅ 最終平均結果圖已儲存至: {plot_filename}")
        plt.show()
    else:
        print("沒有足夠的數據來生成圖表。")

    print("全部流程完成！")