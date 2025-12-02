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
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x

# =============================
# EvalMetricReplayBuffer (從您提供的第二個程式碼塊複製)
# =============================
class EvalMetricReplayBuffer:
    def __init__(self, capacity, lambda_=0.5, alpha=0.6, rho=0.9):
        self.capacity = capacity
        self.buffer = []
        self.lambda_ = lambda_  # λ
        self.alpha = alpha      # α
        self.rho = rho          # ρ
        self.ftotal = 0.0 # 雖然在 sample 中沒有直接用到，但保持與原程式碼一致
        self.position = 0 # 用於追蹤緩衝區寫入位置，但在移除最低f_ji時邏輯會更複雜，這裡簡單處理為追加

    def push(self, state, action, reward, next_state, done):
        # 初始 f_ji 設為目前 buffer 最大值或 1
        # 這裡簡化為固定初始值，因為沒有立即的 TD 誤差可用
        if len(self.buffer) == 0:
            f_ji = 1.0
        else:
            # 找到現有 buffer 中最大的 f_ji 作為新經驗的初始 f_ji
            # 如果沒有經驗則預設為1，避免 max() 呼叫空列表
            f_ji = max((exp["f_ji"] for exp in self.buffer), default=1.0) 
        
        # 初始 td_error 可以先用 reward 的絕對值，之後會更新
        exp = {
            "state": state, "action": action, "reward": reward, "next_state": next_state, "done": done,
            "td_error": abs(reward) + 1e-6,  # 初始用 reward 絕對值近似，避免為0
            "kappa": 1.0, # 初始為1
            "f_ji": f_ji
        }

        # 滿了刪除 f_ji 最低的
        if len(self.buffer) >= self.capacity:
            # 找到 f_ji 最低的索引
            min_idx = min(range(len(self.buffer)), key=lambda i: self.buffer[i]["f_ji"])
            # del self.buffer[min_idx] # 移除
            # 為了效率，如果緩衝區滿了，覆蓋掉 f_ji 最低的那一項。
            # 這種實現方式比純粹的 LRU/FIFO 複雜，但符合 EvalMetric 的邏輯
            self.buffer[min_idx] = exp
        else:
            self.buffer.append(exp) # 尚未滿，直接追加

    def sample(self, batch_size):
        if len(self.buffer) == 0:
            raise IndexError("Cannot sample from an empty buffer.")
        
        f_alpha = np.array([exp["f_ji"] ** self.alpha for exp in self.buffer], dtype=np.float64)
        total = np.sum(f_alpha)
        
        if total == 0: # 如果所有 f_ji 都為 0 (不應該發生，因為有 +1e-6)
            probs = np.ones(len(self.buffer)) / len(self.buffer)
        else:
            probs = f_alpha / total
        
        # 確保機率之和為 1
        probs /= probs.sum()

        idxs = np.random.choice(len(self.buffer), batch_size, p=probs, replace=False) # replace=False 避免重複採樣
        
        batch = [self.buffer[i] for i in idxs]
        return (
            np.stack([b["state"] for b in batch]),
            np.array([b["action"] for b in batch]),
            np.array([b["reward"] for b in batch]),
            np.stack([b["next_state"] for b in batch]),
            np.array([b["done"] for b in batch]),
            idxs
        )

    def update_metrics(self, idxs, td_errors):
        for idx, td in zip(idxs, td_errors):
            exp = self.buffer[idx]
            # 更新 td_error
            exp["td_error"] = abs(td) + 1e-6 # 確保不為0
            # 更新 kappa
            exp["kappa"] *= self.rho
            # 重新計算 f_ji
            exp["f_ji"] = (1 - self.lambda_) * (1 - np.exp(-exp["td_error"])) + self.lambda_ * exp["kappa"]
    
    def __len__(self):
        return len(self.buffer)

# --- DDQN Agent with EMR (修改以移除 Dyna, 整合 EMR) ---
class DDQNAgent:
    def __init__(self, env, state_shape, 
                 buffer_capacity, batch_size,
                 gamma, eps_start, eps_end, eps_decay, lr,
                 emr_lambda=0.5, emr_alpha=0.6, emr_rho=0.9,
                 gradient_clip_value=1.0): # 梯度裁剪參數
        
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
        
        self.replay_buffer = EvalMetricReplayBuffer(buffer_capacity, emr_lambda, emr_alpha, emr_rho)
        
        self.batch_size = batch_size
        
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.steps_done = 0
        self.gradient_clip_value = gradient_clip_value # 儲存梯度裁剪值

    @property
    def current_epsilon(self):
        return self.eps_end + (self.eps_start - self.eps_end) * \
               math.exp(-1. * self.steps_done / self.eps_decay)

    def select_action(self, state_np):
        self.steps_done += 1
        if random.random() > self.current_epsilon:
            with torch.no_grad():
                state_tensor = torch.from_numpy(state_np).unsqueeze(0).float().to(self.device) # (1, 4, 84, 84)
                q_values = self.policy_net(state_tensor)
                return q_values.max(1)[1].item()
        else:
            return self.env.action_space.sample()

    def store_experience(self, state_np, action, reward, next_state_np, done):
        # EMR buffer 的 push 方法會處理初始 f_ji 和 td_error 的設定
        self.replay_buffer.push(state_np, action, reward, next_state_np, done)
        
    def train(self):
        if len(self.replay_buffer) < self.batch_size:
            return None # 如果經驗不足，不進行訓練

        # 從 EMR 經驗池中採樣批次數據、索引
        states_np, actions, rewards, next_states_np, dones, idxs = self.replay_buffer.sample(self.batch_size)
        
        # 將 NumPy 數據轉換為 PyTorch Tensor
        states = torch.from_numpy(states_np).float().to(self.device)
        next_states = torch.from_numpy(next_states_np).float().to(self.device)
        actions = torch.tensor(actions, dtype=torch.long).unsqueeze(1).to(self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1).to(self.device)
        dones = torch.tensor(dones, dtype=torch.float32).unsqueeze(1).to(self.device)

        # 從 policy_net 獲取當前 Q 值 Q(s, a)
        q_values = self.policy_net(states).gather(1, actions)

        # DDQN: 從 policy_net 選擇下一狀態的最佳動作 a'
        next_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)
        # 從 target_net 獲取下一狀態的最佳動作 Q 值 Q_target(s', a')
        next_q_values = self.target_net(next_states).gather(1, next_actions)

        # 計算 TD 目標值
        td_target = rewards + (1 - dones) * self.gamma * next_q_values
        
        # 計算 TD 誤差 (用於損失和 EMR 優先級更新)
        td_error_batch_values = td_target - q_values
        
        # 計算損失 (直接使用 TD 誤差的平方，因為 EMR 不需要額外的權重應用於損失)
        loss = td_error_batch_values.pow(2).mean() # 也可以用 nn.SmoothL1Loss()

        # 優化步驟
        self.optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪 (防止梯度爆炸)
        if self.gradient_clip_value is not None:
            torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.gradient_clip_value)
        self.optimizer.step()

        # 訓練後更新 EMR 經驗的評估指標
        # 將 TD 誤差轉換為 NumPy 陣列
        td_errors_for_emr = td_error_batch_values.detach().squeeze().cpu().numpy()
        self.replay_buffer.update_metrics(idxs, td_errors_for_emr)
        
        return loss.item()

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
        
        if reward == 1.0:
            self.player_score += 1
        elif reward == -1.0:
            self.opponent_score += 1
            
        if self.max_score is not None:
            if self.player_score >= self.max_score or self.opponent_score >= self.max_score:
                terminated = True
        
        if self.max_steps is not None:
            if self.current_step >= self.max_steps:
                truncated = True
        
        return obs, reward, terminated, truncated, info

# --- 輔助函式 ---
def sanitize_filename(name): return re.sub(r'[\\/*?:"<>|]', "_", name)

def save_experiment_results(mean_scores, std_scores, filename_prefix="experiment"):
    result = {"mean": mean_scores.tolist(), "std": std_scores.tolist()}
    output_dir = "experiment_results_ddqn_emr" # 新的輸出目錄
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
    plt.plot(x_ticks, avg_rewards_list, marker='o', linestyle='-'); plt.grid(True); plt.pause(0.001)

# --- 核心實驗函式 (DDQN+EMR 版本) ---
def run_emr_ddqn_experiment(exp_name, averaging_window=10):
    print(f"--- Starting Experiment: {exp_name} ---")
    plt.ion()

    # --- 參數設定 ---
    TOTAL_TIMESTEPS = 20000000
    GAMMA = 0.99
    EPS_START = 1.0; EPS_END = 0.05; EPS_DECAY = 100000
    TARGET_UPDATE_FREQ = 2000 # 步驟數
    LEARNING_STARTS = 10000
    TRAIN_EVERY = 4 # 步驟數
    
    # EMR 相關超參數
    EMR_LAMBDA = 0.5
    EMR_ALPHA = 0.6
    EMR_RHO = 0.9

    # --- 環境設定 ---
    env = gym.make("ALE/Pong-v5")
    # 使用 wrappers 進行預處理，畫面為 [0,1] float, 幀堆疊
    env = AtariPreprocessing(env, grayscale_obs=True, scale_obs=True, frame_skip=1)
    env = PongTerminationWrapper(env, max_score=10, max_steps=1500)
    env = FrameStackObservation(env, 4) # 4 幀堆疊

    agent = DDQNAgent(
        env, state_shape=(4, 84, 84), # 4 幀堆疊的灰度圖像
        buffer_capacity=BUFFER_CAPACITY, batch_size=BATCH_SIZE,
        lr=LEARNING_RATE,
        gamma=GAMMA, eps_start=EPS_START, eps_end=EPS_END, eps_decay=EPS_DECAY,
        emr_lambda=EMR_LAMBDA, emr_alpha=EMR_ALPHA, emr_rho=EMR_RHO,
        gradient_clip_value=GRADIENT_CLIP_VALUE # 傳遞梯度裁剪值
    )
    
    episode_rewards, rewards_batch, avg_rewards_for_plot = [], [], []
    total_steps = 0
    episode_num = 0

    state, info = env.reset()
    episode_reward = 0.0
    
    for step in range(1, TOTAL_TIMESTEPS + 1):
        total_steps = step
        state_np = np.array(state, dtype=np.float32)

        # 1. 選擇動作 (epsilon-greedy)
        action = agent.select_action(state_np)
        
        # 2. 與環境互動
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        # 獎勵裁剪 (Pong 環境的獎勵通常已是 -1, 0, 1，此處保留，但對此類遊戲影響較小)
        clipped_reward = reward 

        next_state_np = np.array(next_state, dtype=np.float32)

        # 3. 儲存真實經驗到 EMR 緩衝區
        agent.store_experience(state_np, action, clipped_reward, next_state_np, done)
        
        # 4. 從 EMR 經驗中訓練網路
        if total_steps >= LEARNING_STARTS and total_steps % TRAIN_EVERY == 0:
            agent.train()

        # 更新狀態和累計獎勵
        state = next_state
        episode_reward += reward
        
        # 5. 定期更新目標網路
        if total_steps > LEARNING_STARTS and total_steps % TARGET_UPDATE_FREQ == 0:
            agent.update_target_network()
           
        # 6. 回合結束處理
        if done:
            episode_num += 1
            
            episode_rewards.append(episode_reward)
            rewards_batch.append(episode_reward)
            
            # 定期計算平均獎勵並繪圖
            if episode_num % averaging_window == 0:
                avg_reward_N_eps = np.mean(rewards_batch)
                avg_rewards_for_plot.append(avg_reward_N_eps)
                rewards_batch = []
                print(f"Run: {exp_name} | Epi: {episode_num} | Steps: {total_steps} | "
                      f"Avg Rew (last {averaging_window}): {avg_reward_N_eps:.2f} | EPS: {agent.current_epsilon:.4f}")
                plot_avg_rewards(avg_rewards_for_plot, exp_name)
            
            # 設置訓練回合上限 (用於比較和控制訓練時長)
            if episode_num == 2000:
                print(f"達到最大訓練回合數 {episode_num}, 提前結束。")
                break
            
            # 重置環境開始新回合
            state, info = env.reset()
            episode_reward = 0.0
    
    # 如果循環結束時仍有未計算的獎勵批次，則計算並添加到圖表中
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
    EXPERIMENT_NAME = "Pong_DDQN_EMR" # 新的實驗名稱
    NUM_RUNS = 3 # 運行次數
    AVERAGING_WINDOW = 10 # 每隔多少回合計算一次平均獎勵

    # --- 學習超參數 (純 DDQN+EMR 版本) ---
    BUFFER_CAPACITY = 20000 # 經驗池容量
    BATCH_SIZE = 64 # 每次訓練從經驗池中採樣的批次大小
    LEARNING_RATE = 1e-4 # Q 網路的學習率
    GRADIENT_CLIP_VALUE = 1.0 # 梯度裁剪值，防止梯度爆炸

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    all_runs_scores = []
    safe_exp_name = sanitize_filename(EXPERIMENT_NAME)

    for i in range(NUM_RUNS):
        run_name = f"{EXPERIMENT_NAME}_Run_{i + 1}"
        scores_for_one_run = run_emr_ddqn_experiment(
            run_name, AVERAGING_WINDOW
        )
        all_runs_scores.append(scores_for_one_run)
    
    print(f"\n{'='*20} 所有 {NUM_RUNS} 次實驗運行完畢，正在處理結果... {'='*20}")
    
    # 對多次運行結果進行統計平均和標準差
    min_len = min(len(scores) for scores in all_runs_scores)
    aligned_scores = np.array([scores[:min_len] for scores in all_runs_scores])
    mean_scores, std_scores = np.mean(aligned_scores, axis=0), np.std(aligned_scores, axis=0)
    
    # 儲存實驗結果到文件
    output_dir, file_basename = save_experiment_results(mean_scores, std_scores, filename_prefix=safe_exp_name)
    
    # 繪製最終平均獎勵圖表
    episodes_axis = np.arange(1, min_len + 1) * AVERAGING_WINDOW
    plt.figure(figsize=(12, 7))
    plt.plot(episodes_axis, mean_scores, label=f'Mean Score (over {NUM_RUNS} runs)', color='blue')
    plt.fill_between(episodes_axis, mean_scores - std_scores, mean_scores + std_scores, 
                     color='blue', alpha=0.2, label='±1 Std Dev')
    plt.title(f"DDQN+EMR Performance on Pong\n({EXPERIMENT_NAME})") # 新的圖表標題
    plt.xlabel("Episode"); plt.ylabel(f"Avg Score per {AVERAGING_WINDOW} Episodes")
    plt.legend(); plt.grid(True); plt.tight_layout()
    
    plot_filename = f"{output_dir}/{file_basename}_plot.png"
    plt.savefig(plot_filename)
    print(f"✅ 最終平均結果圖已儲存至: {plot_filename}")
    
    plt.show()
    print("全部流程完成！")