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
from cVAEIMPOROVE import  ConditionalVAE_Lite,vae_loss_function
from collections import deque, Counter

import collections
import torch
import random

class CVAEOnlineTrainer:
    def __init__(self, world_model, device, batch_size=64, lr=1e-5, beta=0.8):
        self.device = device
        self.vae_model = world_model.vae_model
        self.optimizer = torch.optim.Adam(self.vae_model.parameters(), lr=lr)
        self.batch_size = batch_size
        self.beta = beta
        # 緩衝區儲存帶有計算圖的 Tensors
        self.training_batch = []

    def predict_and_store(self, s_t_np, a_t_int, real_s_t_plus_1_np, real_r_t_plus_1_scalar):
        """
        核心方法：
        1. 執行一次帶計算圖的預測。
        2. 將預測結果和真實目標存入訓練批次。
        3. 返回 NumPy 格式的預測結果給調用者。
        """
        self.vae_model.train() # 確保模型處於訓練模式以構建計算圖

        # 準備輸入 Tensors
        s_t_tensor = torch.from_numpy(s_t_np).unsqueeze(0).float().to(self.device)
        a_t_tensor = torch.tensor([[a_t_int]], dtype=torch.float32).to(self.device)

        # --- 執行一次完整的前向傳播 ---
        # 這裡不能用 torch.no_grad()
        pred_s, pred_r, mu, log_var = self.vae_model(s_t_tensor, a_t_tensor)

        # 準備真實目標 Tensors
        real_s_tensor = torch.from_numpy(real_s_t_plus_1_np).unsqueeze(0).float().to(self.device)
        real_r_tensor = torch.tensor([[real_r_t_plus_1_scalar * 10.0]], dtype=torch.float32).to(self.device)

        # --- 將所有 Tensors (帶計算圖) 存入緩衝區 ---
        self.training_batch.append((pred_s, pred_r, mu, log_var, real_s_tensor, real_r_tensor))

        # --- 將預測結果轉換為 NumPy 並返回給 planning 迴圈 ---
        pred_s_np = pred_s.squeeze(0).cpu().detach().numpy()
        pred_r_scalar = pred_r.item() # 這是 scaled reward
        pred_r_unscaled = np.clip(pred_r_scalar / 10.0, -1.0, 1.0)
        
        return pred_s_np, pred_r_unscaled

    def train_if_ready(self):
        """
        如果緩衝區滿了，就利用已有的帶計算圖的 Tensors 進行訓練。
        """
        if len(self.training_batch) < self.batch_size:
            return

        # 從緩衝區解包所有已經是 Tensor 的數據
        pred_s_list, pred_r_list, mu_list, log_var_list, real_s_list, real_r_list = zip(*self.training_batch)
        
        # 使用 torch.cat 進行堆疊
        pred_s_tensor = torch.cat(pred_s_list, dim=0)
        pred_r_tensor = torch.cat(pred_r_list, dim=0)
        mu_tensor = torch.cat(mu_list, dim=0)
        log_var_tensor = torch.cat(log_var_list, dim=0)
        real_s_tensor = torch.cat(real_s_list, dim=0)
        real_r_tensor = torch.cat(real_r_list, dim=0)

        # 計算損失
        loss, _, _, _ = vae_loss_function(
            pred_s_tensor, real_s_tensor, pred_r_tensor, real_r_tensor, 
            mu_tensor, log_var_tensor, self.beta, 'mse'
        )
        
        self.optimizer.zero_grad()
        loss.backward() # 現在可以正常工作了
        self.optimizer.step()

        # 訓練完清空
        self.training_batch.clear()
        print(f"⚡ CVAE Online Train | Loss: {loss.item() / self.batch_size:.4f}")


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
            return None, None, False # (next_state, reward, done, success_flag)

        self.vae_model.eval()
        with torch.no_grad():
            # <<< MODIFIED: 輸入準備變得更簡單 >>>
            state_tensor = torch.from_numpy(state_np).unsqueeze(0).float().to(self.device)
            action_tensor = torch.tensor([[action]], dtype=torch.float32).to(self.device)

            # -------- 🧩 Step 3: VAE 預測 --------
            # <<< MODIFIED: 模型現在返回完整的下一個狀態 >>>
            pred_next_state_tensor, pred_reward_tensor, mu, log_var = self.vae_model(state_tensor, action_tensor)

            # -------- 🧩 Step 4: 輸出檢查 (保持不變) --------
            if torch.isnan(pred_next_state_tensor).any() or torch.isinf(pred_next_state_tensor).any():
                print("[CRITICAL] VAE produced NaN/Inf in predicted state. Aborting prediction.")
                return None, None, False
            
            if torch.isnan(pred_reward_tensor).any() or torch.isinf(pred_reward_tensor).any():
                print("[CRITICAL] VAE produced NaN/Inf in predicted reward. Aborting prediction.")
                return None, None, False

            # -------- 🧩 Step 5: 轉換並返回 --------
            # <<< MODIFIED: 將完整的狀態 tensor 轉換回 numpy array >>>
            pred_next_state_np = pred_next_state_tensor.squeeze(0).cpu().numpy()
            
            # 獎勵處理邏輯保持不變
            pred_reward = pred_reward_tensor.item()
            pred_r = pred_reward / 10.0
            if pred_r > 1.5 or pred_r < -1.5:
                # print("pred_r > 1.5") # 可以暫時註解掉，避免過多打印
                return None, None, False
            pred_r = np.clip(pred_r, -1.0, 1.0)
            if -0.1 < pred_r < 0.1:
                pred_r = 0.0
            
            if np.isnan(pred_next_state_np).any() or np.isnan(pred_r):
                print("[CRITICAL] Final output contains NaN before returning. Aborting prediction.")
                return None, None, False
            
            # <<< MODIFIED: 返回完整的下一狀態 >>>
            return pred_next_state_np, pred_r, True
        
        
class ExperiencePriorityManager:
    def __init__(self, buffer_capacity: int, alpha: float, w1_init: float, w2_init: float):
        self.priorities = deque(maxlen=buffer_capacity)
        self.sample_counter = Counter()
        self.alpha = 0.6
        self.steps_done = 00
        self._placeholder = np.nan
        
        # <<< NEW: 儲存 EET 權重 >>>
        self.w1 = w1_init
        self.w2 = w2_init
        
    def add_experience(self):
        self.priorities.append(self._placeholder)

    # <<< MODIFIED: 接收兩種誤差來計算最終優先級 >>>
    def update_priorities(self, indices: list[int], td_errors: np.ndarray, bellman_errors: np.ndarray):
        epsilon = 1e-6
        self.steps_done += len(indices)
        for idx, td_err, be_err in zip(indices, td_errors, bellman_errors):
            if idx < len(self.priorities):
                if np.isnan(td_err) or np.isinf(td_err) or np.isnan(be_err) or np.isinf(be_err):
                    self.priorities[idx] = self._placeholder
                else:
                    # <<< NEW: 使用 w1 和 w2 計算加權優先級 >>>
                    priority = self.w1 * abs(td_err) + self.w2 * abs(be_err) + epsilon
                    self.priorities[idx] = float(priority)

    # <<< NEW: 從 EET.py 移植過來的權重更新方法 >>>
    def update_eet_weights(self, zeta=1.2, lr=0.003):
        ratio = self.w1 / (self.w2 + 1e-8)
        dw1 = (zeta - ratio) * (-2 / (self.w1 + self.w2 + 1e-8) ** 2)
        dw2 = -dw1
        self.w1 = max(0.0, self.w1 - lr * dw1)
        self.w2 = max(0.0, self.w2 - lr * dw2)
        total = self.w1 + self.w2
        if total > 0:
            self.w1 /= total
            self.w2 /= total
    
    # sample_planning_starts 和 get_sampling_stats 保持不變，因為它們只依賴於最終計算出的 priorities
    def sample_planning_starts(self, num_samples: int = 1) -> list[int]:
        valid_indices = [i for i, p in enumerate(self.priorities) if not np.isnan(p)]
        if not valid_indices: return []
        valid_priorities = [self.priorities[i] for i in valid_indices]
        powered_priorities = np.array(valid_priorities) ** self.alpha
        total_priority = np.sum(powered_priorities)
        if total_priority == 0:
            probabilities = np.full(len(valid_indices), 1.0 / len(valid_indices))
        else:
            probabilities = powered_priorities / total_priority
        chosen_local_indices = np.random.choice(len(valid_indices), size=min(num_samples, len(valid_indices)), p=probabilities, replace=True)
        final_indices = [valid_indices[i] for i in chosen_local_indices]
        if final_indices: self.sample_counter.update(final_indices)
        return final_indices
        
    def get_sampling_stats(self, top_n: int = 5) -> (list[dict], float):
        if not self.sample_counter: return [], 0.0
        most_common = self.sample_counter.most_common(top_n)
        stats = [{"index": i, "count": c, "td_error": self.priorities[i]} for i, c in most_common if i < len(self.priorities) and not np.isnan(self.priorities[i])]
        self.sample_counter.clear()
        valid_priorities = [p for p in self.priorities if not np.isnan(p)]
        maxt = max(valid_priorities) if valid_priorities else 0.0
        return stats, maxt

# --- <<< MODIFIED: DDQNAgent 整合 EET 優先級計算 >>> ---
class DDQNAgent:
    def __init__(self, env, state_shape, 
                 real_buffer_capacity, virtual_buffer_capacity,
                 real_batch_size, virtual_batch_size,
                 gamma, eps_start, eps_end, eps_decay, lr_real, lr_virtual,
                 alpha, w1_init, w2_init, eet_update_interval): # <<< NEW: 增加 EET 相關參數
        self.env = env
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.state_shape = state_shape; self.num_actions = env.action_space.n
        
        self.policy_net = CNN_DQN(self.state_shape, self.num_actions).to(self.device)
        self.target_net = CNN_DQN(self.state_shape, self.num_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict()); self.target_net.eval()
        
        # <<< MODIFIED: 初始化時傳入 w1 和 w2 >>>
        self.priority_manager = ExperiencePriorityManager(
           buffer_capacity=real_buffer_capacity, alpha=alpha, w1_init=w1_init, w2_init=w2_init
        )
        self.eet_update_interval = eet_update_interval # <<< NEW: 儲存更新間隔

        self.real_optimizer = optim.Adam(self.policy_net.parameters(), lr=lr_real)
        self.virtual_optimizer = optim.Adam(self.policy_net.parameters(), lr=lr_virtual)
        self.real_memory = ReplayBuffer(real_buffer_capacity)
        self.virtual_memory = ReplayBuffer(virtual_buffer_capacity)
        self.real_batch_size = real_batch_size; self.virtual_batch_size = virtual_batch_size
        self.gamma = gamma; self.eps_start = eps_start; self.eps_end = eps_end; self.eps_decay = eps_decay
        self.steps_done = 0

    @property
    def current_epsilon(self):
        return self.eps_end + (self.eps_start - self.eps_end) * math.exp(-1. * self.steps_done / self.eps_decay)

    def select_action(self, state):
        self.steps_done += 1
        if random.random() > self.current_epsilon:
            with torch.no_grad():
                state_tensor = torch.from_numpy(state).unsqueeze(0).to(self.device)
                return self.policy_net(state_tensor).max(1)[1].item()
        else:
            return self.env.action_space.sample()

    def store_experience(self, state, action, reward, next_state, done, is_virtual=False):
        if is_virtual:
            self.virtual_memory.push(state, action, reward, next_state, done)
        else:
            self.priority_manager.add_experience()
            self.real_memory.push(state, action, reward, next_state, done)

    def learn(self, is_virtual=False):
        memory = self.virtual_memory if is_virtual else self.real_memory
        if len(memory) < (self.virtual_batch_size if is_virtual else self.real_batch_size): return
        
        batch_size = self.virtual_batch_size if is_virtual else self.real_batch_size
        optimizer = self.virtual_optimizer if is_virtual else self.real_optimizer
        
        states, actions, rewards, next_states, dones, indices = memory.sample(batch_size)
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
        
        # <<< MODIFIED: 同時計算 TD-error 和 Bellman-error 以更新優先級 >>>
        if not is_virtual:
            with torch.no_grad():
                # 1. 計算 TD-error
                td_errors_tensor = target_q_values - current_q_values
                
                # 2. 計算 Bellman-error
                q_values_next_state_policy = self.policy_net(next_states)
                uniform_probs = torch.ones_like(q_values_next_state_policy) / self.num_actions
                bellman_expect = (q_values_next_state_policy * uniform_probs).sum(dim=1, keepdim=True)
                bellman_errors_tensor = (rewards + self.gamma * (1-dones) * bellman_expect) - current_q_values

                # 3. 轉換為 NumPy 並更新優先級
                td_errors_np = td_errors_tensor.cpu().numpy().flatten()
                bellman_errors_np = bellman_errors_tensor.cpu().numpy().flatten()
                self.priority_manager.update_priorities(indices, td_errors_np, bellman_errors_np)
    
        loss = nn.SmoothL1Loss()(current_q_values, target_q_values)
        optimizer.zero_grad(); loss.backward(); optimizer.step()

    # <<< NEW: 新增代理方法 >>>
    def update_eet_weights(self):
        self.priority_manager.update_eet_weights()

    def update_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
    
    def display_sampling_stats(self, top_n: int = 5):
        stats, maxt = self.priority_manager.get_sampling_stats(top_n=top_n)
        if not stats: print("  [尚無有效的抽樣數據]"); return
        print(f"  --- Top {len(stats)} Most Sampled Planning Starts ---")
        print(f"  Rank | Idx | Count | Priority | Max Priority: {maxt:.4f}")
        for i, stat in enumerate(stats):
            print(f"  #{i+1:<3} | {stat['index']:<12} | {stat['count']:<13} | {stat['td_error']:.6f} ")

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
def show_experience_details(s_t, a_t, r_t, s_t_plus_1,current_d, title_prefix=""):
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
    full_title = f'{title_prefix} | Action: {a_t} | Reward: {r_t:.4f} | ,current_d{current_d}'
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
def run_dynaddqn_experiment(exp_name, world_model, averaging_window,
                            buffer_capacity, batch_size_real, batch_size_virtual,
                            lr_real, lr_virtual, per_alpha, per_w1_init, 
                            per_w2_init, per_eet_update_interval):
    print(f"--- Starting Experiment: {exp_name} ---")
    plt.ion()

    # --- 參數設定 (已為 Pong 調整) ---
    TOTAL_TIMESTEPS = 20000000
    GAMMA = 0.99
    EPS_START = 1.0; EPS_END = 0.05; EPS_DECAY = 100000
    TARGET_UPDATE_FREQ = 2000
    LEARNING_STARTS = 10000
    TRAIN_EVERY = 4

    # --- 環境設定 ---
    env = gym.make("ALE/Pong-v5")
    # KEY: 使用 wrappers，scale_obs=True 使畫面為 [0,1] float
    env = AtariPreprocessing(env, grayscale_obs=True, scale_obs=True, frame_skip=1)
    env = PongTerminationWrapper(env, max_score=10, max_steps=1500)
    env = FrameStackObservation(env, 4)
    planning_freq_multiplier = 8
    PERFORMANCE_LOW_THRESHOLD = -6.0
    FREQ_MULTIPLIER_START = 8
    FREQ_MULTIPLIER_END = 8
    agent = DDQNAgent(
        env,
        state_shape=(4, 84, 84),
        real_buffer_capacity=buffer_capacity, # 使用傳入的參數
        virtual_buffer_capacity=VIRTUAL_BUFFER_CAPACITY, # 這個可以保持固定
        real_batch_size=batch_size_real, # 使用傳入的參數
        virtual_batch_size=batch_size_virtual, # 使用傳入的參數
        lr_real=lr_real, # 使用傳入的參數
        lr_virtual=lr_virtual, # 使用傳入的參數
        gamma=GAMMA, # GAMMA, EPS 等可以保持為內部常數
        eps_start=EPS_START, 
        eps_end=EPS_END, 
        eps_decay=EPS_DECAY,
        alpha=per_alpha, # 使用傳入的參數
        w1_init=per_w1_init, # 使用傳入的參數
        w2_init=per_w2_init, # 使用傳入的參數
        eet_update_interval=per_eet_update_interval # 使用傳入的參數
    )
    
    episode_rewards, rewards_batch, avg_rewards_for_plot = [], [], []
    total_steps = 0
    episode_num = 0
    depth = 2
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
            
        if total_steps >= LEARNING_STARTS and total_steps % (TRAIN_EVERY * 2) == 0:
            
                start_indices = agent.priority_manager.sample_planning_starts(num_samples=4)
                if not start_indices: continue
    
                for original_idx in start_indices:
                    planning_start_idx = max(0, original_idx - depth+1)
                    try:
                        start_experience = agent.real_memory.buffer[planning_start_idx]
                        end_experience = agent.real_memory.buffer[original_idx]
                        start_s, start_a, start_r, start_ns, start_d = end_experience[:5]
                         
                    except IndexError:
                        continue
    
                    current_s = start_experience[0]
                    
                    # --- 執行 planning_depth 步的前向模擬 ---
                    # 我們使用一個簡單的佇列來進行廣度優先的模擬
                    nodes_to_expand = deque([(current_s, 0)]) # (state, current_depth)
                    
                    while nodes_to_expand:
                        
                        current_s_sim, current_d = nodes_to_expand.popleft()
                        
                        if current_d >= depth:
                            continue # 達到最大深度，停止擴展
    
                        # --- 核心改動: 從完整動作空間 {0,1,2,3,4,5} 中隨機抽樣 ---
                        # 我們抽樣 `num_planning_actions` 個動作來探索
                        actions_to_simulate = np.random.choice(6, size=3, replace=False)
                        
                        for p_action in actions_to_simulate:
                            if depth == depth-1:
                                if p_action == start_a:
                                    agent.store_experience(
                                        start_s, start_a, start_r, start_ns, start_d, is_virtual=True
                                    )
                                    continue
                            # --- 使用世界模型進行預測 ---
                            pred_next_s, pred_r, success = world_model.predict(current_s_sim, p_action)
                            
                            if not success:
                                continue # 如果這個分支預測失敗，就跳過它，繼續下一個動作
                            
                            pred_done = (abs(pred_r) > 0.9)
                            if (pred_r > 0.9 or pred_r < -0.5  )  and random.random()<0.0001:
                                show_experience_details(s_t=current_s, a_t=p_action, r_t=pred_r, s_t_plus_1=pred_next_s, current_d= current_d + 1)
                                continue
                            # 將想像出的經驗存入 virtual_memory
                            agent.store_experience(current_s_sim, p_action, pred_r, pred_next_s, False, is_virtual=True)

                            if not pred_done:
                                nodes_to_expand.append((pred_next_s, current_d + 1))
                                
        if total_steps % (TRAIN_EVERY * 12) == 0:
            agent.learn(is_virtual=True)

        # 更新狀態和計數器
        state = next_state
        episode_reward += reward
        
        if total_steps > LEARNING_STARTS and total_steps % TARGET_UPDATE_FREQ == 0:
            agent.update_target_network()
        
            
        if done:
            episode_num += 1
            # <<< NEW: 在每回合結束時，定期更新 EET 權重 >>>
            if episode_num % agent.eet_update_interval == 0:
                agent.update_eet_weights()

            episode_rewards.append(episode_reward); rewards_batch.append(episode_reward)
            
            if episode_num % averaging_window == 0:
                avg_reward_N_eps = np.mean(rewards_batch)
                avg_rewards_for_plot.append(avg_reward_N_eps); rewards_batch = []
                reward_gain = max(0, avg_reward_N_eps - PERFORMANCE_LOW_THRESHOLD)
                bonus_multiplier = math.floor(reward_gain)
                new_multiplier = FREQ_MULTIPLIER_START + bonus_multiplier
                planning_freq_multiplier = int(np.clip(new_multiplier, FREQ_MULTIPLIER_START, FREQ_MULTIPLIER_END))
                # <<< MODIFIED: 更新打印日誌以顯示 w1 和 w2 >>>
                print(f"Epi: {episode_num} | "
                      f"Avg Rew (last {averaging_window}): {avg_reward_N_eps:.2f} | EPS: {agent.current_epsilon:.4f} | "
                      f"w1: {agent.priority_manager.w1:.4f} | w2: {agent.priority_manager.w2:.4f}| mul: {planning_freq_multiplier}")
                plot_avg_rewards(avg_rewards_for_plot, exp_name)

            if episode_num == 2000: break
            state, info = env.reset(); episode_reward = 0.0

    env.close()
    plt.ioff()
    return avg_rewards_for_plot

# --- 主程式 ---
if __name__ == "__main__":
    alpha = 0.7
    EXPERIMENT_NAME = f"Pong_Dyna_EET_16_0.0003_d3 backward"
    NUM_RUNS = 3 # 先跑一次看效果
    AVERAGING_WINDOW = 10
    
    # --- Dyna-Q 超參數 ---
    PLANNING_DEPTH = 2 # 每個真實步驟後進行的規劃深度 (Breadth-First Search)
    VAE_MODEL_PATH = "checkpoints_vae_sequential/best_sequential.pth"

    # --- 學習超參數 ---
    REAL_BUFFER_CAPACITY = 20000
    VIRTUAL_BUFFER_CAPACITY = 20000
    BATCH_SIZE_REAL = 64
    BATCH_SIZE_VIRTUAL = 32
    LEARNING_RATE_REAL = 1e-4
    LEARNING_RATE_VIRTUAL =5e-5 # 虛擬經驗的學習率稍低
    PER_ALPHA = 0.6 # EET.py 中的隱含預設值
    PER_W1_INIT = 0.2 # EET.py 中 TD-error 的初始權重
    PER_W2_INIT = 0.8 # EET.py 中 Bellman-error 的初始權重
    PER_EET_UPDATE_INTERVAL = 10 # 每隔 10 個回合更新一次 w1, w2
    # --- 執行實驗 ---
    if not os.path.exists(VAE_MODEL_PATH):
        print(f"錯誤：找不到 VAE 模型檔案於 {VAE_MODEL_PATH}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        world_model = WorldModel(VAE_MODEL_PATH, device)
        cvae_online_trainer = CVAEOnlineTrainer(
            world_model=world_model,
            batch_size=64, # 增加 batch size
            lr=1e-5,
            device=device
        )
        all_runs_scores = []
        safe_exp_name = sanitize_filename(EXPERIMENT_NAME)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        results_dir = f"results_{safe_exp_name}"
        os.makedirs(results_dir, exist_ok=True)
        print(f"\n實驗結果將儲存於資料夾: '{results_dir}'")


        for i in range(NUM_RUNS):
            run_name = f"{EXPERIMENT_NAME}_Run_{i + 1}"
            scores_for_one_run = run_dynaddqn_experiment(
                exp_name=run_name, 
                world_model=world_model,
                averaging_window=AVERAGING_WINDOW,
                # 傳入所有相關超參數
                buffer_capacity=REAL_BUFFER_CAPACITY,
                batch_size_real=BATCH_SIZE_REAL,
                batch_size_virtual=BATCH_SIZE_VIRTUAL,
                lr_real=LEARNING_RATE_REAL,
                lr_virtual=LEARNING_RATE_VIRTUAL,
                per_alpha=PER_ALPHA,
                per_w1_init=PER_W1_INIT,
                per_w2_init=PER_W2_INIT,
                per_eet_update_interval=PER_EET_UPDATE_INTERVAL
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