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
from trainDDQN import CNN_DQN
from cVAEIMPOROVE import  ConditionalVAE_Lite
from collections import deque, Counter
# --- <<< MODIFIED: WorldModel 適應 Pong 的數據格式和邏輯 >>> ---
class WorldModel:
    def __init__(self, model_path, device, latent_dim=256):
        self.device = device
        # <<< MODIFIED: 初始化我們新的序列 CVAE 模型 (4 in, 4 out) >>>
        self.vae_model = ConditionalVAE_Lite(
            in_channels=4, 
            out_channels=4, 
            latent_dim=latent_dim
        ).to(device)
        
        # 載入邏輯保持不變
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=device)
            self.vae_model.load_state_dict(checkpoint['model_state_dict'])
            self.vae_model.eval()
            print(f"✅ Sequential World Model loaded from {model_path}")
        else:
            raise FileNotFoundError(f"❌ VAE model file not found: {model_path}")

    def predict(self, state_np, action):
        """
        接收一個完整的 [0,1] 範圍的 NumPy 狀態 (4, 84, 84) 和一個整數動作，
        預測完整的下一個狀態和獎勵。
        """
        # -------- 🧩 Step 1 & 2: 輸入檢查與Tensor準備 --------
        if np.isnan(state_np).any():
            print("[CRITICAL] NaN detected in input state. Aborting prediction.")
            return None, None, True, False # (next_state, reward, done, success_flag)

        self.vae_model.eval()
        with torch.no_grad():
            # <<< MODIFIED: 輸入準備變得更簡單 >>>
            state_tensor = torch.from_numpy(state_np).unsqueeze(0).float().to(self.device)
            action_tensor = torch.tensor([[action]], dtype=torch.float32).to(self.device)

            # -------- 🧩 Step 3: VAE 預測 --------
            # <<< MODIFIED: 模型現在返回完整的下一個狀態 >>>
            pred_next_state_tensor, pred_reward_tensor, _, _ = self.vae_model(state_tensor, action_tensor)

            # -------- 🧩 Step 4: 輸出檢查 (保持不變) --------
            if torch.isnan(pred_next_state_tensor).any() or torch.isinf(pred_next_state_tensor).any():
                print("[CRITICAL] VAE produced NaN/Inf in predicted state. Aborting prediction.")
                return None, None, True, False
            
            if torch.isnan(pred_reward_tensor).any() or torch.isinf(pred_reward_tensor).any():
                print("[CRITICAL] VAE produced NaN/Inf in predicted reward. Aborting prediction.")
                return None, None, True, False

            # -------- 🧩 Step 5: 轉換並返回 --------
            # <<< MODIFIED: 將完整的狀態 tensor 轉換回 numpy array >>>
            pred_next_state_np = pred_next_state_tensor.squeeze(0).cpu().numpy()
            
            # 獎勵處理邏輯保持不變
            pred_reward = pred_reward_tensor.item()
            pred_r = pred_reward / 10.0
            if pred_r > 1.5 or pred_r < -1.5:
                # print("pred_r > 1.5") # 可以暫時註解掉，避免過多打印
                return None, None, True, False
            pred_r = np.clip(pred_r, -1.0, 1.0)
            if -0.1 < pred_r < 0.1:
                pred_r = 0.0
            
            if np.isnan(pred_next_state_np).any() or np.isnan(pred_r):
                print("[CRITICAL] Final output contains NaN before returning. Aborting prediction.")
                return None, None, True, False
            
            # <<< MODIFIED: 返回完整的下一狀態 >>>
            return pred_next_state_np, pred_r, False, True
        
        
class ExperiencePriorityManager:


    def __init__(self, buffer_capacity: int, alpha: float):
        """
        初始化優先級管理器。

        Args:
            buffer_capacity (int): 對應的 ReplayBuffer 的最大容量 (maxlen)。
            alpha (float): 優先級取樣的指數。alpha=0 表示均勻取樣，
                           alpha>0 會傾向於選擇 TD-error 更高的經驗。
        """
        if not buffer_capacity > 0:
            raise ValueError("Buffer capacity must be a positive integer.")
        if not alpha >= 0:
            raise ValueError("Alpha must be non-negative.")

        # 使用 deque 並設定 maxlen，使其行為與 ReplayBuffer 完全同步。
        # 當新項目 append() 時，如果已滿，最左邊 (最舊) 的項目會自動被丟棄。
        self.priorities = deque(maxlen=buffer_capacity)
        self.sample_counter = Counter()

        
        self.alpha_start = 1

        self.alpha_end = 0.6

        self.alpha_decay = 300000
        self.steps_done = 0
        self._placeholder = np.nan
        
        print(f"✅ ExperiencePriorityManager initialized with capacity={buffer_capacity} and alpha={self.alpha}")
    @property
    def alpha(self):
            return self.alpha_end + (self.alpha_start - self.alpha_end) * \
                   math.exp(-1. * self.steps_done / self.alpha_decay)
    def add_experience(self):
        """
        當一個新經驗被加入到主 ReplayBuffer 時，必須呼叫此方法。
        這會在此處加入一個佔位符，以保持與 ReplayBuffer 的同步。
        """
        self.priorities.append(self._placeholder)

    def update_td_errors(self, indices: list[int], td_errors: np.ndarray):
        """
        根據 Agent 學習後計算出的 TD-error 來更新對應經驗的優先級。

        Args:
            indices (list[int]): 從 ReplayBuffer 中取樣出來的經驗的索引列表。
            td_errors (np.ndarray): 對應於 indices 的 TD-error 陣列 (應為絕對值)。
        """
        # 使用一個小的 epsilon 來防止 TD-error 為 0 的經驗永遠無法被選中
        epsilon = 1e-6
        self.steps_done += 4
        for idx, error in zip(indices, td_errors):
            # 確保索引在有效範圍內
            if idx < len(self.priorities):
                # 檢查傳入的 error 是否為 NaN 或無效值
                if np.isnan(error) or np.isinf(error):
                    # 如果更新的 TD-error 是無效的，我們也將其標記為 placeholder，
                    # 使其不會被選中。
                    self.priorities[idx] = self._placeholder
                else:
                    self.priorities[idx] = float(abs(error)) + epsilon

    def sample_planning_starts(self, num_samples: int = 1) -> list[int]:
        """
        根據 PER 演算法，加權隨機抽樣一個或多個經驗的索引作為規劃的起點。
        TD-error 越高的經驗被選中的機率越大。

        Args:
            num_samples (int): 要抽樣的起點數量。

        Returns:
            list[int]: 被選中的經驗在 ReplayBuffer 中的索引列表。如果沒有可用的
                       有效經驗，則返回空列表。
        """
        # 1. 過濾掉所有無效的優先級 (即那些還是 placeholder 的)
        valid_indices = []
        valid_priorities = []
        for i, p in enumerate(self.priorities):
            if not np.isnan(p):
                valid_indices.append(i)
                valid_priorities.append(p)
        
        if not valid_indices:
            # 如果沒有任何一個經驗被評估過，就無法取樣
            return []

        # 2. 根據 alpha 計算權重
        # P(i) = p_i^alpha / sum(p_j^alpha)
        powered_priorities = np.array(valid_priorities) ** self.alpha
        total_priority = np.sum(powered_priorities)

        if total_priority == 0:
            # 如果所有有效優先級都是0 (加上epsilon後幾乎不可能)，則退化為均勻採樣
            probabilities = np.full(len(valid_indices), 1.0 / len(valid_indices))
        else:
            probabilities = powered_priorities / total_priority

        # 3. 根據計算出的機率分佈進行抽樣
        # np.random.choice 需要從 `valid_indices` 中抽樣，而不是從 `range(len(self.priorities))`
        # 參數 `p` 是對應於 `valid_indices` 的機率
        chosen_local_indices = np.random.choice(
            len(valid_indices), 
            size=min(num_samples, len(valid_indices)), # 防止抽樣數超過可選項
            p=probabilities,
            replace=True # 允許可重複抽樣，適用於多次規劃
        )
        
        # 4. 將抽樣到的局部索引轉換回在 ReplayBuffer 中的原始索引
        final_indices = [valid_indices[i] for i in chosen_local_indices]
        #if random.random()<0.005:
            #print(self.priorities[final_indices[0]],max(self.priorities),min(self.priorities))
        if final_indices:
            self.sample_counter.update(final_indices)
        return final_indices
    def get_sampling_stats(self, top_n: int = 5) -> list[dict]:
        """
        獲取最常被抽樣的經驗的統計數據，並重置計數器。

        Args:
            top_n (int): 要回傳的排名最高的樣本數量。

        Returns:
            A list of dictionaries, where each dictionary contains:
            {'index': int, 'count': int, 'td_error': float}.
            The list is sorted by count in descending order.
        """
        if not self.sample_counter:
            return [],0.0
            
        # 獲取最常見的 N 個 (索引, 次數) pairs
        most_common_samples = self.sample_counter.most_common(top_n)
        
        stats = []
        for index, count in most_common_samples:
            # 確保索引仍然有效 (雖然不太可能失效，但這是一個好的防禦性措施)
            if index < len(self.priorities):
                # 我們儲存的 priority 就是 td_error + epsilon
                td_error = self.priorities[index]
                if not np.isnan(td_error):
                    stats.append({
                        "index": index,
                        "count": count,
                        "td_error": td_error
                    })
        
        # <<< NEW: 重置計數器，為下一個統計週期做準備 >>>
        self.sample_counter.clear()
        maxt = max(self.priorities)
        return stats, maxt
# --- Dyna-DDQN Agent (與 MountainCar 版本結構相同) ---
class DDQNAgent:
    def __init__(self, env,alpha, state_shape, 
                 real_buffer_capacity, virtual_buffer_capacity,
                 real_batch_size, virtual_batch_size,
                 gamma, eps_start, eps_end, eps_decay, lr_real, lr_virtual):
        self.env = env
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Agent using device: {self.device}")

        self.state_shape = state_shape
        self.num_actions = env.action_space.n
        
        self.policy_net = CNN_DQN(self.state_shape, self.num_actions).to(self.device)
        self.target_net = CNN_DQN(self.state_shape, self.num_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.priority_manager = ExperiencePriorityManager(
           buffer_capacity=real_buffer_capacity, 
           alpha=alpha
       )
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
        if is_virtual:
            self.virtual_memory.push(state, action, reward, next_state, done)
        else:
            # 這是關鍵一步：在將經驗推入 ReplayBuffer 之前，
            # 先通知管理器即將有新經驗加入。
            self.priority_manager.add_experience()
            
            # 然後正常地將經驗存入 ReplayBuffer
            self.real_memory.push(state, action, reward, next_state, done)

        
    def learn(self, is_virtual=False):
        memory = self.virtual_memory if is_virtual else self.real_memory
        batch_size = self.virtual_batch_size if is_virtual else self.real_batch_size
        optimizer = self.virtual_optimizer if is_virtual else self.real_optimizer
    
        if len(memory) < batch_size:
            return
    

        states, actions, rewards, next_states, dones, indices = memory.sample(batch_size)
        
        # --- Code from here is mostly the same ---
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
        
        # --- <<< FIX 2: Add Priority Update Logic >>> ---
        # Only update priorities when learning from real experiences
        td_errors_tensor = (target_q_values - current_q_values).abs().detach()

        # 4. 用最新的 (indices, td_errors) 更新 PriorityManager
        td_errors = td_errors_tensor.cpu().numpy().flatten()
        # *** 關鍵一步：只有在從真實經驗學習時才更新優先級 ***
        if not is_virtual:
            self.priority_manager.update_td_errors(indices, td_errors)
    
        # Loss calculation and backpropagation remain the same
        loss = nn.SmoothL1Loss()(current_q_values, target_q_values)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    def update_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
    def display_sampling_stats(self, top_n: int = 5):
        """
        從 Priority Manager 獲取並顯示最常被抽樣的規劃起點的統計數據。
        """
        stats, maxt = self.priority_manager.get_sampling_stats(top_n=top_n)
        
        if not stats:
            print("  [尚無有效的抽樣數據]")
            return
            
        print(f"  --- Top {len(stats)} Most Sampled Planning Starts (since last report) ---")
        print(f"  Rank | Buffer Index | Times Sampled | Current TD-Error | max{maxt}")
        print("  " + "-"*58)
        
        for i, stat in enumerate(stats):
            rank = i + 1
            index = stat['index']
            count = stat['count']
            td_error = stat['td_error']
            
            print(f"  #{rank:<3} | {index:<12} | {count:<13} | {td_error:.6f} ")
        
        print("  " + "-"*58)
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
def save_single_run_results(scores, run_name, output_dir):
    """將單次運行的分數列表儲存到指定的資料夾中。"""
    # 確保資料夾存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 清理檔案名稱並設定完整路徑
    filename = f"{output_dir}/{sanitize_filename(run_name)}.json"
    
    # 準備要儲存的資料
    result = {
        "run_name": run_name,
        "scores": scores
    }
    
    # 寫入 JSON 檔案
    with open(filename, "w") as f:
        json.dump(result, f, indent=2)
    print(f"✔️ 單次實驗結果已儲存至: {filename}")

def sanitize_filename(name): return re.sub(r'[\\/*?:"<>|]', "_", name)
### <<< MODIFIED: 修改原始函式以接收 output_dir 參數 >>> ###
def save_experiment_summary(mean_scores, std_scores, output_dir, filename_prefix="experiment"):
    """將所有實驗的匯總結果（平均值、標準差）儲存到指定的資料夾中。"""
    result = {"mean": mean_scores.tolist(), "std": std_scores.tolist()}
    
    # 使用傳入的資料夾路徑
    file_basename = f"{filename_prefix}_summary"
    filename = f"{output_dir}/{file_basename}.json"
    
    with open(filename, "w") as f:
        json.dump(result, f, indent=2)
    print(f"✅ 實驗總結已儲存至: {filename}")
    
    # 返回檔案基本名稱，方便後續繪圖函式使用
    return file_basename

class ReplayBuffer:
    """一個標準的、先進先出的經驗重播緩衝區。"""
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        if (np.isnan(state).any() or np.isnan(reward) or np.isnan(next_state).any()):
            print(f"NAN{np.isnan(state).any()},{np.isnan(reward)},{np.isnan(next_state).any()}")
            return
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        num_samples = min(batch_size, len(self.buffer))
        indices = random.sample(range(len(self.buffer)), num_samples)
        samples = [self.buffer[i] for i in indices]
        
        # 將樣本數據解壓縮
        states, actions, rewards, next_states, dones = zip(*samples)
        
        # 轉換為 NumPy 陣列
        states = np.array(states)
        actions = np.array(actions)
        rewards = np.array(rewards)
        next_states = np.array(next_states)
        dones = np.array(dones)
    
        return states, actions, rewards, next_states, dones, indices

    def __len__(self):
        return len(self.buffer)
def show_experience_details(s_t, a_t, r_t, s_t_plus_1, title_prefix=""):
    """
    接收一個完整的經驗 (s, a, r, s') 並將其詳細可視化。
    s_t 和 s_t_plus_1 應該是 NumPy 陣列，形狀為 (4, 84, 84)。
    """
    # 檢查輸入是否為 NumPy 陣列，如果不是（例如是 Tensor），則進行轉換
    if not isinstance(s_t, np.ndarray):
        s_t = s_t.squeeze().cpu().numpy()
    if not isinstance(s_t_plus_1, np.ndarray):
        s_t_plus_1 = s_t_plus_1.squeeze().cpu().numpy()

    # 確保陣列有 3 個維度
    if s_t.ndim != 3 or s_t_plus_1.ndim != 3:
        print(f"[可視化錯誤] 輸入的狀態維度不正確。預期 (4, 84, 84)，得到 s_t: {s_t.shape}, s_t+1: {s_t_plus_1.shape}")
        return

    # 創建一個 2x4 的網格來顯示 8 張圖片
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    
    # 設置主標題
    full_title = f'{title_prefix} | Action: {a_t} | Reward: {r_t:.4f}'
    fig.suptitle(full_title, fontsize=16)

    # 繪製構成 s_t 的 4 張歷史幀
    for frame_idx in range(4):
        ax = axes[0, frame_idx]
        ax.imshow(s_t[frame_idx], cmap='gray', vmin=0, vmax=1)
        ax.set_title(f's_t [Frame {frame_idx}]')
        ax.axis('off')

    # 繪製構成 s_{t+1} 的 4 張歷史幀
    for frame_idx in range(4):
        ax = axes[1, frame_idx]
        ax.imshow(s_t_plus_1[frame_idx], cmap='gray', vmin=0, vmax=1)
        ax.set_title(f's_t+1 [Frame {frame_idx}]')
        ax.axis('off')

    # 調整佈局以防止標題重疊
    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    
    # 使用 pause 而不是 show，這樣它就不會阻塞主訓練迴圈
    # plt.pause(0.01) 
    
    # 在交互式環境 (如 Jupyter) 中，可以直接使用 show()
    plt.show()

def plot_avg_rewards(avg_rewards_list, exp_name): # 保持不變
    plt.figure(1, figsize=(10, 5)); plt.clf()
    plt.title(f"Training... ({exp_name})"); plt.xlabel("Episode Block (x10)"); plt.ylabel("Average Reward")
    x_ticks = [(i + 1) * 10 for i in range(len(avg_rewards_list))]
    plt.plot(x_ticks, avg_rewards_list, linestyle='-'); plt.grid(True); plt.pause(0.001)

# --- <<< MODIFIED: 核心實驗函式改為 Pong 版本 >>> ---
def run_dynaddqn_experiment(exp_name, world_model,alpha, averaging_window=10):
    print(f"--- Starting Experiment: {exp_name} ---")
    plt.ion()

    # --- 參數設定 (已為 Pong 調整) ---
    TOTAL_TIMESTEPS = 20000000
    GAMMA = 0.99
    EPS_START = 1.0; EPS_END = 0.05; EPS_DECAY = 100000
    TARGET_UPDATE_FREQ = 2000
    LEARNING_STARTS = 10000
    TRAIN_EVERY = 4
    PLANNING_EPSILON = 0
    # --- 環境設定 ---
    env = gym.make("ALE/Pong-v5")
    # KEY: 使用 wrappers，scale_obs=True 使畫面為 [0,1] float
    env = AtariPreprocessing(env, grayscale_obs=True, scale_obs=True, frame_skip=1)
    env = PongTerminationWrapper(env, max_score=10, max_steps=1500)
    env = FrameStackObservation(env, 4)

    agent = DDQNAgent(
        env,alpha, state_shape=(4, 84, 84),
        real_buffer_capacity=REAL_BUFFER_CAPACITY, virtual_buffer_capacity=VIRTUAL_BUFFER_CAPACITY,
        real_batch_size=BATCH_SIZE_REAL, virtual_batch_size=BATCH_SIZE_VIRTUAL,
        lr_real=LEARNING_RATE_REAL, lr_virtual=LEARNING_RATE_VIRTUAL,
        gamma=GAMMA, eps_start=EPS_START, eps_end=EPS_END, eps_decay=EPS_DECAY
    )
    
    episode_rewards, rewards_batch, avg_rewards_for_plot = [], [], []
    total_steps = 0
    episode_num = 0
    mone=0
    one=0
    zero=0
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
        
            
            if total_steps % (4 * 4) == 0:
                nodes=[]
                #start_indices = agent.priority_manager.sample_planning_starts(num_samples=1)
                #if not start_indices: continue

                # 從起點開始初始化規劃節點
                #nodes = [agent.real_memory.buffer[index][0] for index in start_indices]
                nodes = [next_state]
            planning_aborted = False
            new_nodes = []
            
            for current_s in nodes:
                    for p_action in PONG_PLANNING_ACTIONS: 
                        # 使用世界模型預測
                        pred_next_s, pred_r, pred_done, success = world_model.predict(current_s, p_action)
                        if not success:
                            # 如果預測失敗 (返回了NaN)
                            print(f"[PLANNING] World Model failed at step {total_steps}. Aborting this planning sequence.")
                            planning_aborted = True # 設置中止標誌
                            break # 跳出最內層的 p_action 迴圈
                    
                        # 只有在預測成功時才儲存經驗
                        agent.store_experience(
                                current_s, p_action, round(pred_r, 3),
                                pred_next_s, pred_done, is_virtual=True
                            )
                        if pred_r > 0.9 :#or pred_r < -0.5 :
                            '''show_experience_details(
                                s_t=current_s, 
                                a_t=p_action, 
                                r_t=pred_r, 
                                s_t_plus_1=pred_next_s,
                                title_prefix=f"Imagined Experience (Step {step})"
                            )'''
                            continue
                        new_nodes.append(pred_next_s)
                    
                    if planning_aborted:
                        break # 跳出中間的 `for current_s...` 迴圈
            nodes = new_nodes

        if total_steps % (TRAIN_EVERY * 8) == 0:
            agent.learn(is_virtual=True)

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
                      f"Avg Rew (last {averaging_window}): {avg_reward_N_eps:.2f} | EPS: {agent.current_epsilon:.4f} | alpha: {agent.priority_manager.alpha:.2f}")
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
    alpha = 0.7
    EXPERIMENT_NAME = f"Pong_Dyna_DDQN_32_0.00003_d4"
    NUM_RUNS = 3 # 先跑一次看效果
    AVERAGING_WINDOW = 10
    
    # --- Dyna-Q 超參數 ---
    PLANNING_DEPTH = 3 # 每個真實步驟後進行的規劃深度 (Breadth-First Search)
    VAE_MODEL_PATH = "checkpoints_vae_sequential/best_sequential.pth"

    # --- 學習超參數 ---
    REAL_BUFFER_CAPACITY = 20000
    VIRTUAL_BUFFER_CAPACITY = 20000
    BATCH_SIZE_REAL = 64
    BATCH_SIZE_VIRTUAL = 32
    LEARNING_RATE_REAL = 1e-4
    LEARNING_RATE_VIRTUAL = 3e-5 # 虛擬經驗的學習率稍低
    
    # --- 執行實驗 ---
    if not os.path.exists(VAE_MODEL_PATH):
        print(f"錯誤：找不到 VAE 模型檔案於 {VAE_MODEL_PATH}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        world_model = WorldModel(VAE_MODEL_PATH, device)
        
        all_runs_scores = []
        safe_exp_name = sanitize_filename(EXPERIMENT_NAME)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        results_dir = f"results_{safe_exp_name}"
        os.makedirs(results_dir, exist_ok=True)
        print(f"\n實驗結果將儲存於資料夾: '{results_dir}'")


        for i in range(NUM_RUNS):
            run_name = f"{EXPERIMENT_NAME}_Run_{i + 1}"
            scores_for_one_run = run_dynaddqn_experiment(
                run_name, world_model,alpha, AVERAGING_WINDOW
            )
            
            ### <<< NEW: 每次實驗結束後，立即儲存該次的 JSON 檔案 >>> ###
            save_single_run_results(scores_for_one_run, run_name, results_dir)
            
            all_runs_scores.append(scores_for_one_run)
        
        print(f"\n{'='*20} 所有 {NUM_RUNS} 次實驗運行完畢，正在處理總結結果... {'='*20}")
        
        min_len = min(len(scores) for scores in all_runs_scores)
        aligned_scores = np.array([scores[:min_len] for scores in all_runs_scores])
        mean_scores, std_scores = np.mean(aligned_scores, axis=0), np.std(aligned_scores, axis=0)
        
        ### <<< MODIFIED: 呼叫修改後的儲存函式，並傳入新的資料夾路徑 >>> ###
        summary_basename = save_experiment_summary(mean_scores, std_scores, results_dir, filename_prefix=safe_exp_name)

        episodes_axis = np.arange(1, min_len + 1) * AVERAGING_WINDOW
        plt.figure(figsize=(12, 7))
        plt.plot(episodes_axis, mean_scores, label=f'Mean Score (over {NUM_RUNS} runs)', color='purple')
        plt.fill_between(episodes_axis, mean_scores - std_scores, mean_scores + std_scores, 
                         color='purple', alpha=0.2, label='±1 Std Dev')
        plt.title(f"Dyna-DDQN Performance on Pong\n({EXPERIMENT_NAME})")
        plt.xlabel("Episode"); plt.ylabl(f"Avg Score per {AVERAGING_WINDOW} Episodes")
        plt.legend(); plt.grid(True); plt.tight_layout()
        
        ### <<< MODIFIED: 將最終的圖表也儲存到新的專屬資料夾中 >>> ###
        plot_filename = f"{results_dir}/{summary_basename}_plot.png"
        plt.savefig(plot_filename)
        print(f"✅ 最終平均結果圖已儲存至: {plot_filename}")
        
        plt.show()
        print("全部流程完成！")