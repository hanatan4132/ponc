import gymnasium as gym
import cv2  # 導入 OpenCV
import numpy as np
from collections import deque
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import random
import math
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation


# --- CNN 模型 (無需修改) ---
class CNN_DQN(nn.Module):
    def __init__(self, input_shape, num_actions):
        super(CNN_DQN, self).__init__()
        self.input_channels = input_shape[0]
        self.conv_layers = nn.Sequential(
            nn.Conv2d(self.input_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU()
        )
        dummy_input = torch.zeros(1, *input_shape)
        conv_output_size = self.conv_layers(dummy_input).view(1, -1).size(1)
        self.fc_layers = nn.Sequential(
            nn.Linear(conv_output_size, 512),
            nn.ReLU(),
            nn.Linear(512, num_actions)
        )
        print(f"CNN Input Shape: (1, {input_shape[0]}, {input_shape[1]}, {input_shape[2]})")
        print(f"卷積層輸出尺寸 (Flattened): {conv_output_size}")

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x

# --- 經驗回放緩衝區 (無需修改) ---
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    def sample(self, batch_size):
        states, actions, rewards, next_states, dones = zip(*random.sample(self.buffer, batch_size))
        return np.array(states), actions, rewards, np.array(next_states), dones
    def __len__(self):
        return len(self.buffer)

# --- DDQN Agent (無需修改) ---
# Agent 的設計本來就是接收一個 NumPy array，所以不需要改動
class DDQNAgent:
    def __init__(self, env, state_shape, buffer_capacity=50000, batch_size=64, gamma=0.99, 
                 eps_start=1.0, eps_end=0.1, eps_decay=100000, lr=1e-4):
        self.env = env
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        self.state_shape = state_shape # 我們手動傳入 (4, 84, 84)
        self.num_actions = env.action_space.n
        
        self.policy_net = CNN_DQN(self.state_shape, self.num_actions).to(self.device)
        self.target_net = CNN_DQN(self.state_shape, self.num_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.memory = ReplayBuffer(buffer_capacity)
        
        self.batch_size = batch_size
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.steps_done = 0

    @property
    def current_epsilon(self):
        return self.eps_end + (self.eps_start - self.eps_end) * \
               math.exp(-1. * self.steps_done / self.eps_decay)

    def select_action(self, state):
        self.steps_done += 1
        if random.random() > self.current_epsilon:
            with torch.no_grad():
                state_tensor = torch.from_numpy(state).unsqueeze(0).to(self.device)
                q_values = self.policy_net(state_tensor)
                return q_values.max(1)[1].item()
        else:
            return self.env.action_space.sample()

    def learn(self):
        if len(self.memory) < self.batch_size: return
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        states = torch.from_numpy(states).to(self.device)
        next_states = torch.from_numpy(next_states).to(self.device)
        actions = torch.tensor(actions, device=self.device, dtype=torch.int64).unsqueeze(1)
        rewards = torch.tensor(rewards, device=self.device, dtype=torch.float32).unsqueeze(1)
        dones = torch.tensor(dones, device=self.device, dtype=torch.float32).unsqueeze(1)
        current_q_values = self.policy_net(states).gather(1, actions)
        with torch.no_grad():
            next_actions = self.policy_net(next_states).max(1)[1].unsqueeze(1)
            next_q_values = self.target_net(next_states).gather(1, next_actions)
            target_q_values = rewards + self.gamma * next_q_values * (1 - dones)
        loss = nn.SmoothL1Loss()(current_q_values, target_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def update_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

# --- 繪圖函式 (無需修改) ---
def plot_avg_rewards(avg_rewards_list):
    plt.figure(1, figsize=(10, 5))
    plt.clf(); plt.title("Training..."); plt.xlabel("Episode Block (x10)"); plt.ylabel("Average Reward")
    x_ticks = [(i + 1) * 10 for i in range(len(avg_rewards_list))]
    plt.plot(x_ticks, avg_rewards_list, marker='o', linestyle='-'); plt.grid(True); plt.pause(0.001)

if __name__ == "__main__":
    plt.ion()

    # ✅ 改為 Pong 環境
    env = gym.make("ALE/Pong-v5", render_mode="rgb_array")
    env = AtariPreprocessing(env, grayscale_obs=True, scale_obs=True, frame_skip=1)
    env = FrameStackObservation(env, 4)
    model_path = "DQN/pong_cnn_model.pth"

    FRAME_STACK_SIZE = 4
    STATE_SHAPE = (FRAME_STACK_SIZE, 84, 84)  # wrappers 已經處理好
    NUM_EPISODES = 2000 
    REPLAY_BUFFER_CAPACITY = 20000
    BATCH_SIZE = 64
    LEARNING_RATE = 0.0001
    GAMMA = 0.99
    EPS_START = 1.0
    EPS_END = 0.05
    EPS_DECAY = 200000
    TARGET_UPDATE_FREQ = 2000
    LEARNING_STARTS = 10000 
    TRAIN_EVERY = 4

    agent = DDQNAgent(
        env, state_shape=STATE_SHAPE,
        buffer_capacity=REPLAY_BUFFER_CAPACITY, 
        batch_size=BATCH_SIZE, 
        lr=LEARNING_RATE, gamma=GAMMA, 
        eps_start=EPS_START, eps_end=EPS_END, eps_decay=EPS_DECAY
    )
    
    episode_rewards, rewards_batch, avg_rewards_for_plot = [], [], []
    total_steps = 0
    RENDER_EPISODES = True  
    RENDER_EVERY_N_EPISODES = 1 
    
    frame_stack = deque(maxlen=FRAME_STACK_SIZE)

    for i_episode in range(NUM_EPISODES):
        state, info = env.reset()
        #state = np.array(state).transpose(2, 0, 1)  # (H,W,C) → (C,H,W)

        episode_reward = 0
        done = False

        while not done:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            
            #next_state = np.array(next_state).transpose(2, 0, 1)
            
            done = terminated or truncated

            agent.memory.push(state, action, reward, next_state, done)
            state = next_state
            episode_reward += reward
            total_steps += 1

            if total_steps > 10000 and total_steps % 4 == 0:
                agent.learn()

            if total_steps > 10000 and total_steps % 2500 == 0:
                agent.update_target_network()
    
        episode_rewards.append(episode_reward)
        rewards_batch.append(episode_reward)
        
        if (i_episode + 1) % 10 == 0:
            avg_reward_10_eps = np.mean(rewards_batch)
            avg_rewards_for_plot.append(avg_reward_10_eps)
            rewards_batch = []
            overall_avg_reward = np.mean(episode_rewards[-100:])
            print(f"Epi: {i_episode+1}, Steps: {total_steps}, Avg Rew (last 10): {avg_reward_10_eps:.2f}, "
                  f"Overall Avg (last 100): {overall_avg_reward:.2f}, EPS: {agent.current_epsilon:.4f}")
            plot_avg_rewards(avg_rewards_for_plot)
    
    import os
    os.makedirs("DQN", exist_ok=True)
    torch.save(agent.policy_net.state_dict(), model_path)

    print(f"模型已儲存至: {model_path}")
    env.close()
    print("訓練完成！")
    plt.ioff()
    plt.show()