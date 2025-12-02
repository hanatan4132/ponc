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
from gymnasium.spaces import Discrete
class RestrictActionWrapper(gym.Wrapper):
    def __init__(self, env, valid_actions):
        super().__init__(env)
        self._valid_actions = valid_actions
        self.action_space = Discrete(len(self._valid_actions))

    def step(self, action):
        real_action = self._valid_actions[action]
        return self.env.step(real_action)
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
# Prioritized Replay Buffer (從之前的提示中複製)
# =============================
class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha=0.6, beta=0.4):
        self.capacity = capacity
        self.buffer = []
        self.priorities = []
        self.alpha = alpha
        self.beta = beta
        self.position = 0

    def push(self, transition, td_error, bellman_error, w1=0.5, w2=0.5):
        # 優先級的計算方式與 DDQNAgent 中使用的相同
        priority = (w1 * abs(td_error) + w2 * abs(bellman_error) + 1e-6)
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
            self.priorities.append(priority)
        else:
            self.buffer[self.position] = transition
            self.priorities[self.position] = priority
            self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        scaled_priorities = np.array(self.priorities) ** self.alpha
        probs = scaled_priorities / np.sum(scaled_priorities)
        indices = np.random.choice(len(self.buffer), batch_size, p=probs)
        samples = [self.buffer[i] for i in indices]
        total = len(self.buffer)
        weights = (total * probs[indices]) ** (-self.beta)
        weights /= weights.max()
        return samples, indices, torch.tensor(weights, dtype=torch.float32)

    def update_priorities(self, indices, td_errors, bellman_errors, w1=0.5, w2=0.5):
        for i, td, be in zip(indices, td_errors, bellman_errors):
            self.priorities[i] = w1 * abs(td) + w2 * abs(be) + 1e-6

    def __len__(self):
        return len(self.buffer)

# --- DDQN Agent with PER (修改以移除 Dyna, 整合 PER) ---
class DDQNAgent:
    def __init__(self, env, state_shape, 
                 buffer_capacity, batch_size,
                 gamma, eps_start, eps_end, eps_decay, lr,
                 alpha=0.6, beta=0.4, w1=0.2, w2=0.8, eet_update_interval=10):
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
        
        # PER 相關權重及更新頻率
        self.w1 = w1
        self.w2 = w2
        self.eet_update_interval = eet_update_interval # 用於更新 w1, w2 的回合數間隔

    @property
    def current_epsilon(self):
        return self.eps_end + (self.eps_start - self.eps_end) * \
               math.exp(-1. * self.steps_done / self.eps_decay)

    def select_action(self, state_np):
        self.steps_done += 1
        if random.random() > self.current_epsilon:
            with torch.no_grad():
                # state_np 已經是 [0,1] 範圍的 float NumPy 陣列 (4, 84, 84)
                state_tensor = torch.from_numpy(state_np).unsqueeze(0).float().to(self.device) # (1, 4, 84, 84)
                q_values = self.policy_net(state_tensor)
                return q_values.max(1)[1].item()
        else:
            return self.env.action_space.sample()

    def store_experience(self, state_np, action, reward, next_state_np, done):
        # 將 NumPy 陣列轉換為 PyTorch Tensor
        state_tensor = torch.from_numpy(state_np).unsqueeze(0).float().to(self.device)
        next_state_tensor = torch.from_numpy(next_state_np).unsqueeze(0).float().to(self.device)

        with torch.no_grad():
            # 計算當前狀態-動作的 Q 值
            q_sa = self.policy_net(state_tensor)[0, action].item()
            
            # DDQN 目標計算: 使用 policy_net 選擇下一動作, target_net 評估其 Q 值
            next_actions_for_target = self.policy_net(next_state_tensor).argmax(dim=1, keepdim=True)
            next_q_value = self.target_net(next_state_tensor).gather(1, next_actions_for_target).item()
            td_target = reward + (1 - done) * self.gamma * next_q_value
            td_error = td_target - q_sa

            # Bellman 誤差計算 (根據原始 PER 範例的意圖)
            # 使用 policy_net 預測下一狀態的所有動作 Q 值，並假設一個均勻隨機策略來計算 Bellman 期望
            num_actions = self.num_actions
            q_values_next_state_policy = self.policy_net(next_state_tensor).squeeze() # (num_actions,)
            uniform_probs = torch.ones(num_actions, device=self.device) / num_actions # 均勻機率 (num_actions,)
            bellman_expect = (q_values_next_state_policy * uniform_probs).sum().item()
            bellman_error = reward + self.gamma * bellman_expect - q_sa

        # 經驗以 NumPy 形式儲存，並傳遞誤差及權重以計算優先級
        transition = (state_np, action, reward, next_state_np, done)
        self.replay_buffer.push(transition, td_error, bellman_error, self.w1, self.w2)
        
    def train(self):
        if len(self.replay_buffer) < self.batch_size:
            return

        # 從優先級經驗池中採樣批次數據、索引和重要性採樣權重
        batch_transitions, indices, weights = self.replay_buffer.sample(self.batch_size)
        
        # 解包批次數據
        states_np, actions, rewards, next_states_np, dones = zip(*batch_transitions)

        # 將 NumPy 數據轉換為 PyTorch Tensor
        states = torch.from_numpy(np.array(states_np)).float().to(self.device)
        next_states = torch.from_numpy(np.array(next_states_np)).float().to(self.device)
        actions = torch.tensor(actions, dtype=torch.long).unsqueeze(1).to(self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1).to(self.device)
        dones = torch.tensor(dones, dtype=torch.float32).unsqueeze(1).to(self.device)
        weights = weights.unsqueeze(1).to(self.device) # (batch_size, 1)

        # 從 policy_net 獲取當前 Q 值 Q(s, a)
        q_values = self.policy_net(states).gather(1, actions)

        # DDQN: 從 policy_net 選擇下一狀態的最佳動作 a'
        next_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)
        # 從 target_net 獲取下一狀態的最佳動作 Q 值 Q_target(s', a')
        next_q_values = self.target_net(next_states).gather(1, next_actions)

        # 計算 TD 目標值
        td_target = rewards + (1 - dones) * self.gamma * next_q_values
        # 計算 TD 誤差 (用於損失和優先級更新)
        td_error_batch = td_target - q_values

        # 計算帶有重要性採樣權重的損失
        loss = (weights * td_error_batch.pow(2)).mean()

        # 優化步驟
        self.optimizer.zero_grad()
        loss.backward()

        self.optimizer.step()

        # 訓練後更新優先級
        with torch.no_grad():
            num_actions = self.num_actions
            # 重新計算批次中的 Bellman 誤差
            q_values_next_state_policy_batch = self.policy_net(next_states) # (batch_size, num_actions)
            uniform_probs_batch = torch.ones_like(q_values_next_state_policy_batch).to(self.device) / num_actions
            bellman_expect_batch = (q_values_next_state_policy_batch * uniform_probs_batch).sum(dim=1, keepdim=True) # (batch_size, 1)
            bellman_errors_batch = (rewards + self.gamma * bellman_expect_batch - q_values).squeeze().tolist()
        
        self.replay_buffer.update_priorities(indices, td_error_batch.detach().squeeze().tolist(), bellman_errors_batch, self.w1, self.w2)

    def update_eet_weights(self, zeta=1.2, lr=0.003):
        """
        根據 EET (Error Expectation Trade-off) 策略動態調整 TD 誤差和 Bellman 誤差的權重。
        """
        ratio = self.w1 / (self.w2 + 1e-8)
        # 此處的導數計算是基於原始 PER 實現的特定形式
        dw1 = (zeta - ratio) * (-2 / (self.w1 + self.w2 + 1e-8) ** 2)
        dw2 = -dw1
        self.w1 = max(0.0, self.w1 - lr * dw1)
        self.w2 = max(0.0, self.w2 - lr * dw2)
        total = self.w1 + self.w2
        self.w1 /= total
        self.w2 /= total
        # print(f"w1: {self.w1:.4f}, w2: {self.w2:.4f}") # 可選: 打印權重以便追蹤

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

# --- 輔助函式與類別 ---
def sanitize_filename(name): return re.sub(r'[\\/*?:"<>|]', "_", name)

def save_experiment_results(mean_scores, std_scores, filename_prefix="experiment"):
    result = {"mean": mean_scores.tolist(), "std": std_scores.tolist()}
    output_dir = "experiment_results_ddqn_per" # 新的輸出目錄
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
def save_run_reward_log(episode_nums, avg_rewards, run_name, averaging_window):
    """
    將單次實驗的 Episode 和 Avg Rew 數據以指定格式儲存到 TXT 文件中。
    格式: Episode  Avg_Rew
    """
    output_dir = "EET" # 專門用於存放每次 Run 的 TXT 日誌
    os.makedirs(output_dir, exist_ok=True)
    
    # 檔案名稱格式: Pong_DDQN_PER_Run_1.txt
    filename = f"{output_dir}/{run_name}.txt"
    
    # 刪除檔案名稱中可能有的 ":", "/", 等特殊符號
    sanitized_filename = sanitize_filename(filename)
    
    with open(sanitized_filename, "w") as f:
        # 紀錄檔頭資訊
        f.write(f"# Run Name: {run_name}\n")
        f.write(f"# Averaging Window: {averaging_window} episodes\n")
        f.write("# Episode\tAvg_Rew\n")
        
        for ep, avg_rew in zip(episode_nums, avg_rewards):
            # 儲存格式: 10   -9.90
            f.write(f"{ep}\t{avg_rew:.2f}\n")
            
    print(f"✅ 實驗 {run_name} 的獎勵日誌已儲存至: {sanitized_filename}")
# --- <<< MODIFIED: 核心實驗函式為 DDQN+PER 版本 >>> ---
def run_per_ddqn_experiment(exp_name, averaging_window=10):
    print(f"--- Starting Experiment: {exp_name} ---")
    plt.ion()

    # --- 參數設定 ---
    TOTAL_TIMESTEPS = 20000000
    GAMMA = 0.99
    EPS_START = 1.0; EPS_END = 0.05; EPS_DECAY = 100000
    TARGET_UPDATE_FREQ = 2000 # 步驟數
    LEARNING_STARTS = 10000
    TRAIN_EVERY = 4 # 步驟數
    
    # PER 相關超參數
    PER_ALPHA = 0.6
    PER_BETA = 0.4
    PER_W1_INIT = 0.2 # 優先級中 TD 誤差的初始權重
    PER_W2_INIT = 0.8 # 優先級中 Bellman 誤差的初始權重
    PER_EET_UPDATE_INTERVAL = 10 # 用於更新 w1, w2 權重數值的回合數間隔

    # --- 環境設定 ---
    env = gym.make("ALE/Pong-v5")
    # 使用 wrappers 進行預處理，畫面為 [0,1] float, 幀堆疊
    env = AtariPreprocessing(env, grayscale_obs=True, scale_obs=True, frame_skip=1)
    env = PongTerminationWrapper(env, max_score=10, max_steps=1500)
    VALID_PONG_ACTIONS = [0, 2, 3] # NOOP, UP, DOWN
    env = RestrictActionWrapper(env, VALID_PONG_ACTIONS)
    env = FrameStackObservation(env, 4)

    agent = DDQNAgent(
        env, state_shape=(4, 84, 84), # 4 幀堆疊的灰度圖像
        buffer_capacity=BUFFER_CAPACITY, batch_size=BATCH_SIZE,
        lr=LEARNING_RATE,
        gamma=GAMMA, eps_start=EPS_START, eps_end=EPS_END, eps_decay=EPS_DECAY,
        alpha=PER_ALPHA, beta=PER_BETA, w1=PER_W1_INIT, w2=PER_W2_INIT,
        eet_update_interval=PER_EET_UPDATE_INTERVAL
    )
    
    episode_rewards, rewards_batch, avg_rewards_for_plot = [], [], []
    episode_nums_for_log = [] 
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
        if reward!= 0:
            ra = env.action_space.sample()
            for _ in range(7):
                next_state, _, _, _, info = env.step(ra)
        done = terminated or truncated
        
        # 獎勵裁剪 (Pong 環境的獎勵通常已是 -1, 0, 1，此處保留，但對此類遊戲影響較小)
        clipped_reward = reward 

        next_state_np = np.array(next_state, dtype=np.float32)

        # 3. 儲存真實經驗到 PER 緩衝區
        agent.store_experience(state_np, action, clipped_reward, next_state_np, done)
        
        # 4. 從真實經驗中訓練網路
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
            
            # 定期更新 PER 的 w1, w2 權重
            if episode_num % agent.eet_update_interval == 0:
                agent.update_eet_weights()

            episode_rewards.append(episode_reward)
            rewards_batch.append(episode_reward)
            
            # 定期計算平均獎勵並繪圖
            if episode_num % averaging_window == 0:
                avg_reward_N_eps = np.mean(rewards_batch)
                avg_rewards_for_plot.append(avg_reward_N_eps)
                episode_nums_for_log.append(episode_num)
                rewards_batch = []
                print(f"Run: {exp_name} | Epi: {episode_num} | Steps: {total_steps} | "
                      f"Avg Rew (last {averaging_window}): {avg_reward_N_eps:.2f} | EPS: {agent.current_epsilon:.4f} | "
                      f"w1: {agent.w1:.4f} | w2: {agent.w2:.4f}")
                plot_avg_rewards(avg_rewards_for_plot, exp_name)
            
            # 設置訓練回合上限 (用於比較和控制訓練時長)
            if episode_num == 2000:
                print(f"達到最大訓練回合數 {episode_num}, 提前結束。")
                break
            
            # 重置環境開始新回合
            state, info = env.reset()
            episode_reward = 0.0
    if rewards_batch:
        avg_reward_N_eps = np.mean(rewards_batch)
        avg_rewards_for_plot.append(avg_reward_N_eps)
        print(f"Run: {exp_name} | Epi: {episode_num} | Steps: {total_steps} | "
                f"Avg Rew (last {len(rewards_batch)}): {avg_reward_N_eps:.2f} | EPS: {agent.current_epsilon:.4f} | "
                f"w1: {agent.w1:.4f} | w2: {agent.w2:.4f}")
        plot_avg_rewards(avg_rewards_for_plot, exp_name)
    save_run_reward_log(episode_nums_for_log, avg_rewards_for_plot, exp_name, averaging_window)
    env.close()
    plt.ioff()
    save_final_model(agent, exp_name)
    return avg_rewards_for_plot
    # 如果循環結束時仍有未計算的獎勵批次，則計算並添加到圖表中
    
def save_final_model(agent, run_name):
    """
    儲存訓練完成的 policy_net 模型參數。
    """
    output_dir = "DQN_models"
    os.makedirs(output_dir, exist_ok=True)
    
    # 清理檔案名稱中的非法字元
    sanitized_name = sanitize_filename(run_name)
    model_path = os.path.join(output_dir, f"{sanitized_name}_final.pth")
    
    # 儲存 policy_net 的 state_dict
    torch.save(agent.policy_net.state_dict(), model_path)
    print(f"✅ Final model for '{run_name}' saved to: {model_path}")
# --- 主程式 ---
if __name__ == "__main__":
    EXPERIMENT_NAME = "Pong_DDQN_EET2" # 新的實驗名稱
    NUM_RUNS = 4 # 運行次數
    AVERAGING_WINDOW = 10 # 每隔多少回合計算一次平均獎勵

    # --- 學習超參數 (純 DDQN+PER 版本，無需 Dyna 相關參數) ---
    BUFFER_CAPACITY = 20000 # 經驗池容量
    BATCH_SIZE = 64 # 每次訓練從經驗池中採樣的批次大小
    LEARNING_RATE = 1e-4 # Q 網路的學習率

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    all_runs_scores = []
    safe_exp_name = sanitize_filename(EXPERIMENT_NAME)

    for i in range(NUM_RUNS):
        run_name = f"{EXPERIMENT_NAME}_Run_{i + 1}"
        scores_for_one_run = run_per_ddqn_experiment(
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
    plt.plot(episodes_axis, mean_scores, label=f'Mean Score (over {NUM_RUNS} runs)', color='purple')
    plt.fill_between(episodes_axis, mean_scores - std_scores, mean_scores + std_scores, 
                     color='purple', alpha=0.2, label='±1 Std Dev')
    plt.title(f"DDQN+PER Performance on Pong\n({EXPERIMENT_NAME})") # 新的圖表標題
    plt.xlabel("Episode"); plt.ylabel(f"Avg Score per {AVERAGING_WINDOW} Episodes")
    plt.legend(); plt.grid(True); plt.tight_layout()
    
    plot_filename = f"{output_dir}/{file_basename}_plot.png"
    plt.savefig(plot_filename)
    print(f"✅ 最終平均結果圖已儲存至: {plot_filename}")
    
    plt.show()
    print("全部流程完成！")