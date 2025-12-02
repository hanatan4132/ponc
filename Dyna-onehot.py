import gymnasium as gym
import numpy as np
from collections import deque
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
import torch.nn.functional as F

from cVAEIMPOROVE import  ConditionalVAE_Lite
# <<< KEY CHANGE: 將 CNN_DQN 整合進來並修改 >>>
# 我們在這裡定義 CNN_DQN，並移除 forward pass 中的 / 255.0
# 以便它可以直接處理由 wrapper 產生的 [0.0, 1.0] 範圍的 float 數據
class CNN_DQN(nn.Module):
    def __init__(self, input_shape, num_actions):
        super(CNN_DQN, self).__init__()
        self.input_channels = input_shape[0]
        self.conv_layers = nn.Sequential(
            nn.Conv2d(self.input_channels, 32, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU()
        )
        # 動態計算扁平化後的大小
        with torch.no_grad():
            dummy_input = torch.zeros(1, *input_shape)
            conv_output_size = self.conv_layers(dummy_input).view(1, -1).size(1)
            
        self.fc_layers = nn.Sequential(
            nn.Linear(conv_output_size, 512), nn.ReLU(),
            nn.Linear(512, num_actions)
        )
        print(f"DQN Input Shape: {input_shape}, Actions: {num_actions}")

    def forward(self, x):
        # 假設 x 已經是 [0.0, 1.0] 範圍的 float tensor
        # 因此，移除了 x = x.float() / 255.0
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x

# --- <<< MODIFIED: WorldModel 適應 Pong 的數據格式和邏輯 >>> ---
class WorldModel:
    # <<< MODIFIED: 在 __init__ 中接收 num_actions >>>
    def __init__(self, model_path, device, num_actions):
        self.device = device
        self.num_actions = num_actions # 儲存動作數量
        
        # <<< MODIFIED: 初始化模型時傳入 num_actions >>>
        self.vae_model = ConditionalVAE_Lite(in_channels=2, out_channels=1, latent_dim=128, num_actions=self.num_actions).to(device)
        
        # 載入邏輯保持不變
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=device)
            try:
                self.vae_model.load_state_dict(checkpoint['model_state_dict'])
            except (KeyError, TypeError):
                self.vae_model.load_state_dict(checkpoint)
            self.vae_model.eval()
            print(f"World model loaded from {model_path}")
        else:
            raise FileNotFoundError(f"VAE model file not found: {model_path}")

    def predict(self, frame_t_minus_1_np, frame_t_np, action):
        """
        接收两个 [0,1] 範圍的 float NumPy 幀和一個 *整數* 動作，預測下一幀和獎勵。
        """
        self.vae_model.eval()
        with torch.no_grad():
            frame1 = torch.from_numpy(frame_t_minus_1_np).unsqueeze(0).unsqueeze(0).float().to(self.device)
            frame2 = torch.from_numpy(frame_t_np).unsqueeze(0).unsqueeze(0).float().to(self.device)
            state_tensor = torch.cat([frame1, frame2], dim=1)
            
            # --- <<< 核心修改：將整數動作轉換為 one-hot 張量 >>> ---
            # 1. 將整數動作轉換為 LongTensor
            action_int_tensor = torch.tensor([action], dtype=torch.long).to(self.device)
            # 2. 使用 F.one_hot 進行轉換
            action_tensor = F.one_hot(action_int_tensor, num_classes=self.num_actions).float()
            
            # 使用 VAE 進行預測
            pred_next_frame_tensor, pred_reward_tensor, _, _ = self.vae_model(state_tensor, action_tensor)
            
            # 後續邏輯保持不變
            pred_next_frame_np = pred_next_frame_tensor.squeeze().cpu().numpy()
            pred_reward = pred_reward_tensor.item()
            pred_r = pred_reward / 10 # 假設您仍然需要這個縮放
            return pred_next_frame_np, pred_r, False


# --- Dyna-DDQN Agent (與 MountainCar 版本結構相同) ---
class DDQNAgent:
    def __init__(self, env, state_shape, 
                 real_buffer_capacity, virtual_buffer_capacity,
                 real_batch_size, virtual_batch_size,
                 gamma, eps_start, eps_end, eps_decay, lr_real, lr_virtual,
                 lr_virtual_start=1e-4, lr_virtual_end=1e-5, lr_virtual_decay_steps=50000):
        self.env = env
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Agent using device: {self.device}")
        
        self.state_shape = state_shape
        self.num_actions = env.action_space.n
        
        self.policy_net = CNN_DQN(self.state_shape, self.num_actions).to(self.device)
        self.target_net = CNN_DQN(self.state_shape, self.num_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.real_optimizer = optim.Adam(self.policy_net.parameters(), lr=lr_real)
        self.virtual_optimizer = optim.Adam(self.policy_net.parameters(), lr=lr_virtual)
        
        self.real_memory = ReplayBuffer(real_buffer_capacity)
        self.virtual_memory = ReplayBuffer(virtual_buffer_capacity)
        
        self.real_batch_size = real_batch_size
        self.virtual_batch_size = virtual_batch_size
        
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.steps_done = 0
        self.virtual_optimizer = optim.Adam(self.policy_net.parameters(), lr=lr_virtual_start)
        # <<< NEW: 儲存學習率衰減的相關參數 >>>
        self.lr_virtual_start = lr_virtual_start
        self.lr_virtual_end = lr_virtual_end
        self.lr_virtual_decay_steps = lr_virtual_decay_steps
    def update_virtual_lr(self):
        """
        根據當前的 total_steps 線性衰減 virtual_optimizer 的學習率。
        """
        # 計算衰減進度 (從 0.0 到 1.0)
        progress = min(1.0, self.steps_done / self.lr_virtual_decay_steps)
        
        # 線性插值計算新的學習率
        new_lr = self.lr_virtual_start + progress * (self.lr_virtual_end - self.lr_virtual_start)
        
        # 將新的學習率應用到優化器
        for param_group in self.virtual_optimizer.param_groups:
            param_group['lr'] = new_lr

    @property
    def current_virtual_lr(self):
        """一個輔助屬性，方便從外部讀取當前的虛擬學習率。"""
        return self.virtual_optimizer.param_groups[0]['lr']
    
    @property
    def current_epsilon(self):
        return self.eps_end + (self.eps_start - self.eps_end) * \
               math.exp(-1. * self.steps_done / self.eps_decay)

    def select_action(self, state):
        self.steps_done += 1
        if random.random() > self.current_epsilon:
            with torch.no_grad():
                # state 已經是 [0,1] float, 直接轉 tensor
                state_tensor = torch.from_numpy(state).unsqueeze(0).to(self.device)
                q_values = self.policy_net(state_tensor)
                return q_values.max(1)[1].item()
        else:
            return self.env.action_space.sample()

    def store_experience(self, state, action, reward, next_state, done, is_virtual=False):
        memory = self.virtual_memory if is_virtual else self.real_memory
        memory.push(state, action, reward, next_state, done)
        
    def learn(self, is_virtual=False):
        memory = self.virtual_memory if is_virtual else self.real_memory
        batch_size = self.virtual_batch_size if is_virtual else self.real_batch_size
        optimizer = self.virtual_optimizer if is_virtual else self.real_optimizer

        if len(memory) < batch_size: return
        
        states, actions, rewards, next_states, dones = memory.sample(batch_size)
        # Buffer 中的數據是 numpy, 轉為 float tensor
        states = torch.from_numpy(states).float().to(self.device)
        next_states = torch.from_numpy(next_states).float().to(self.device)
        actions = torch.tensor(actions, device=self.device, dtype=torch.int64).unsqueeze(1)
        rewards = torch.tensor(rewards, device=self.device, dtype=torch.float32).unsqueeze(1)
        dones = torch.tensor(dones, device=self.device, dtype=torch.float32).unsqueeze(1)

        current_q_values = self.policy_net(states).gather(1, actions)
        with torch.no_grad():
            next_actions = self.policy_net(next_states).max(1)[1].unsqueeze(1)
            next_q_values = self.target_net(next_states).gather(1, next_actions)
            target_q_values = rewards + self.gamma * next_q_values * (1 - dones)
        
        loss = nn.SmoothL1Loss()(current_q_values, target_q_values)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    def update_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
class PongTerminationWrapper(gym.Wrapper):
    """
    一個自定義的包裝器，用於根據得分或最大步數提前終止 Pong 環境。
    """
    def __init__(self, env, max_score=3, max_steps=2000):
        """
        初始化包裝器。

        :param env: 要包裝的 Gymnasium 環境。
        :param max_score: 當任一玩家達到此分數時，回合結束。設為 None 以禁用。
        :param max_steps: 當總步數達到此值時，回合結束。設為 None 以禁用。
        """
        super().__init__(env)
        self.max_score = max_score
        self.max_steps = max_steps
        
        # 用於跟蹤當前回合狀態的變數
        self.player_score = 0
        self.opponent_score = 0
        self.current_step = 0
        print(f"PongTerminationWrapper 已啟用：最大分數={self.max_score}, 最大步數={self.max_steps}")

    def reset(self, **kwargs):
        """
        重置環境，並同時重置計分器和計步器。
        """
        # 重置底層環境
        obs, info = self.env.reset(**kwargs)
        
        # 重置內部狀態
        self.player_score = 0
        self.opponent_score = 0
        self.current_step = 0
        
        return obs, info

    def step(self, action):
        """
        執行一步，並檢查是否滿足新的終止條件。
        """
        # 執行底層環境的一步
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # --- 根據我們的規則更新狀態 ---
        self.current_step += 1
        
        if reward == 1.0:
            self.player_score += 1
        elif reward == -1.0:
            self.opponent_score += 1
            
        # --- 檢查新的終止條件 ---
        # 1. 分數條件 (這是一個遊戲內的終止，所以使用 terminated)
        if self.max_score is not None:
            if self.player_score >= self.max_score or self.opponent_score >= self.max_score:
                #print(f"回合因分數達到 {self.player_score} vs {self.opponent_score} 而提前結束。")
                terminated = True
        
        # 2. 步數條件 (這是一個外部限制，所以使用 truncated)
        if self.max_steps is not None:
            if self.current_step >= self.max_steps:
                #print(f"回合因達到最大步數 {self.max_steps} 而提前結束。")
                truncated = True
        
        # 返回可能已被修改的 terminated 和 truncated 標誌
        return obs, reward, terminated, truncated, info
# --- 輔助函式與類別 ---
def sanitize_filename(name): return re.sub(r'[\\/*?:"<>|]', "_", name)
def save_experiment_results(mean_scores, std_scores, filename_prefix="experiment"):
    # ... (保持不變)
    result = {"mean": mean_scores.tolist(), "std": std_scores.tolist()}
    output_dir = "experiment_results_dynaddqn"
    os.makedirs(output_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = f"{output_dir}/{filename_prefix}_{timestamp}.json"
    with open(filename, "w") as f: json.dump(result, f, indent=2)
    print(f"✅ 實驗結果已儲存至: {filename}")
    return output_dir, f"{filename_prefix}_{timestamp}"

class ReplayBuffer: # 保持不變
    def __init__(self, capacity): self.buffer = deque(maxlen=capacity)
    def push(self, state, action, reward, next_state, done): self.buffer.append((state, action, reward, next_state, done))
    def sample(self, batch_size):
        states, actions, rewards, next_states, dones = zip(*random.sample(self.buffer, batch_size))
        # 數據已經是 float32, 直接轉換
        return np.array(states, dtype=np.float32), actions, rewards, np.array(next_states, dtype=np.float32), dones
    def __len__(self): return len(self.buffer)
def show_tensor_img(img, title):
    
    plt.imshow(img, cmap='gray')
    plt.title(title)
    plt.axis('off')
    plt.show()

def plot_avg_rewards(avg_rewards_list, exp_name): # 保持不變
    plt.figure(1, figsize=(10, 5)); plt.clf()
    plt.title(f"Training... ({exp_name})"); plt.xlabel("Episode Block (x10)"); plt.ylabel("Average Reward")
    x_ticks = [(i + 1) * 10 for i in range(len(avg_rewards_list))]
    plt.plot(x_ticks, avg_rewards_list, marker='o', linestyle='-'); plt.grid(True); plt.pause(0.001)

# --- <<< MODIFIED: 核心實驗函式改為 Pong 版本 >>> ---
def run_dynaddqn_experiment(exp_name, world_model, planning_depth, averaging_window=10):
    print(f"--- Starting Experiment: {exp_name} ---")
    plt.ion()

    # --- 參數設定 (已為 Pong 調整) ---
    TOTAL_TIMESTEPS = 20000000
    GAMMA = 0.99
    EPS_START = 1.0; EPS_END = 0.05; EPS_DECAY = 100000
    TARGET_UPDATE_FREQ = 2000
    LEARNING_STARTS = 10000
    TRAIN_EVERY = 4
    LEARNING_RATE_VIRTUAL_START = 0.00003 # 初始虛擬學習率 (較高)
    LEARNING_RATE_VIRTUAL_END = 0.00001  # 最終虛擬學習率 (非常低)
    VIRTUAL_LR_DECAY_STEPS = 150000     # 在 50 萬步內完成衰減
    # --- 環境設定 ---
    env = gym.make("ALE/Pong-v5")
    # KEY: 使用 wrappers，scale_obs=True 使畫面為 [0,1] float
    env = AtariPreprocessing(env, grayscale_obs=True, scale_obs=True, frame_skip=1)
    env = PongTerminationWrapper(env, max_score=10, max_steps=1500)
    env = FrameStackObservation(env, 4)

    agent = DDQNAgent(
        env, state_shape=(4, 84, 84),
        real_buffer_capacity=REAL_BUFFER_CAPACITY, virtual_buffer_capacity=VIRTUAL_BUFFER_CAPACITY,
        real_batch_size=BATCH_SIZE_REAL, virtual_batch_size=BATCH_SIZE_VIRTUAL,
        lr_real=LEARNING_RATE_REAL, lr_virtual=LEARNING_RATE_VIRTUAL,
        gamma=GAMMA, eps_start=EPS_START, eps_end=EPS_END, eps_decay=EPS_DECAY
        ,lr_virtual_start=LEARNING_RATE_VIRTUAL_START, 
        lr_virtual_end=LEARNING_RATE_VIRTUAL_END,
        lr_virtual_decay_steps=VIRTUAL_LR_DECAY_STEPS,
    )
    
    episode_rewards, rewards_batch, avg_rewards_for_plot = [], [], []
    total_steps = 0
    episode_num = 0

    state, info = env.reset()
    episode_reward = 0.0
    PONG_PLANNING_ACTIONS = [0, 2, 3]
    for step in range(1, TOTAL_TIMESTEPS + 1):
        total_steps = step
        # 將 LazyFrames 轉換為 NumPy array
        state_np = np.array(state, dtype=np.float32)

        # 1. 真實互動
        action = agent.select_action(state_np)
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        # 使用裁剪後的獎勵來穩定學習
        clipped_reward = reward

        # 將 LazyFrames 轉換為 NumPy array
        next_state_np = np.array(next_state, dtype=np.float32)

        # 2. 將真實經驗存入 real_memory
        agent.store_experience(state_np, action, clipped_reward, next_state_np, done, is_virtual=False)
        
        # 3. 從真實經驗中學習
        if total_steps >= LEARNING_STARTS and total_steps % TRAIN_EVERY == 0:
            agent.learn(is_virtual=False)
        
        if total_steps >= LEARNING_STARTS and total_steps % 4 == 0 :
            if total_steps % (4 * 4) == 0:
                frame_tm1 = state_np[-2]
                frame_t = state_np[-1]
                nodes = [(state_np, frame_tm1, frame_t)]
            
            
            new_nodes = []
            for current_s, f_tm1, f_t in nodes:
                for p_action in PONG_PLANNING_ACTIONS: 
                    # 使用世界模型預測
                    pred_f_t1, pred_r, pred_done = world_model.predict(f_tm1, f_t, p_action)
                    
                    # 構建虛擬的 next_state
                    pred_next_s = np.roll(current_s, -1, axis=0)
                    pred_next_s[-1, :, :] = pred_f_t1
                    #if pred_r > 0.1 or pred_r < -0.1:
                        #show_tensor_img(pred_next_s[-1, :, :], pred_r)
                    agent.store_experience(
                        current_s, p_action,round(pred_r,3), # 同樣裁剪虛擬獎勵
                        pred_next_s, pred_done, is_virtual=True
                    )
                    new_nodes.append((pred_next_s, f_t, pred_f_t1))
            nodes = new_nodes
        
        if total_steps % (TRAIN_EVERY * 13) == 0:
            
            agent.learn(is_virtual=True)
            
            #agent.update_virtual_lr()
        
        # 更新狀態和計數器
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
                      f"Avg Rew (last {averaging_window}): {avg_reward_N_eps:.2f} | EPS: {agent.current_epsilon:.4f}"f"LR_virtual: {agent.current_virtual_lr:.2e}")
                plot_avg_rewards(avg_rewards_for_plot, exp_name)
            if episode_num == 2000:
                break
            state, info = env.reset()
            episode_reward = 0.0

    env.close()
    plt.ioff()
    return avg_rewards_for_plot

# --- 主程式 ---
if __name__ == "__main__":
    EXPERIMENT_NAME = "Pong_Dyna_DDQN_one-hot_"
    NUM_RUNS = 3 # 先跑一次看效果
    AVERAGING_WINDOW = 10
    
    # --- Dyna-Q 超參數 ---
    PLANNING_DEPTH = 4 # 每個真實步驟後進行的規劃深度 (Breadth-First Search)
    VAE_MODEL_PATH = "checkpoints_vae_onehot/model_epoch_105_1.1056.pth"

    # --- 學習超參數 ---
    REAL_BUFFER_CAPACITY = 20000
    VIRTUAL_BUFFER_CAPACITY = 20000
    BATCH_SIZE_REAL = 64
    BATCH_SIZE_VIRTUAL = 32
    LEARNING_RATE_REAL = 1e-4
    LEARNING_RATE_VIRTUAL = 3e-5 # 虛擬經驗的學習率稍低
    num_actions = 6
    # --- 執行實驗 ---
    if not os.path.exists(VAE_MODEL_PATH):
        print(f"錯誤：找不到 VAE 模型檔案於 {VAE_MODEL_PATH}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        world_model = WorldModel(VAE_MODEL_PATH, device, num_actions=num_actions)
        
        all_runs_scores = []
        safe_exp_name = sanitize_filename(EXPERIMENT_NAME)

        for i in range(NUM_RUNS):
            run_name = f"{EXPERIMENT_NAME}_Run_{i + 1}"
            scores_for_one_run = run_dynaddqn_experiment(
                run_name, world_model, PLANNING_DEPTH, AVERAGING_WINDOW
            )
            all_runs_scores.append(scores_for_one_run)
        
        print(f"\n{'='*20} 所有 {NUM_RUNS} 次實驗運行完畢，正在處理結果... {'='*20}")
        
        min_len = min(len(scores) for scores in all_runs_scores)
        aligned_scores = np.array([scores[:min_len] for scores in all_runs_scores])
        mean_scores, std_scores = np.mean(aligned_scores, axis=0), np.std(aligned_scores, axis=0)
        
        output_dir, file_basename = save_experiment_results(mean_scores, std_scores, filename_prefix=safe_exp_name)
        
        episodes_axis = np.arange(1, min_len + 1) * AVERAGING_WINDOW
        plt.figure(figsize=(12, 7))
        plt.plot(episodes_axis, mean_scores, label=f'Mean Score (over {NUM_RUNS} runs)', color='purple')
        plt.fill_between(episodes_axis, mean_scores - std_scores, mean_scores + std_scores, 
                         color='purple', alpha=0.2, label='±1 Std Dev')
        plt.title(f"Dyna-DDQN Performance on Pong\n({EXPERIMENT_NAME})")
        plt.xlabel("Episode"); plt.ylabel(f"Avg Score per {AVERAGING_WINDOW} Episodes")
        plt.legend(); plt.grid(True); plt.tight_layout()
        
        plot_filename = f"{output_dir}/{file_basename}_plot.png"
        plt.savefig(plot_filename)
        print(f"✅ 最終平均結果圖已儲存至: {plot_filename}")
        
        plt.show()
        print("全部流程完成！")