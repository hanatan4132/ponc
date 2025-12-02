import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import torch
import os
from collections import deque
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation
import torch.nn.functional as F
import ale_py
# 引入你的模型定義 (假設這些檔案在同一個目錄下)
from cvae_reverse import ReverseConditionalVAE # 請確保檔名正確
from trainDDQN import CNN_DQN # 請確保檔名正確

# --- 動作映射 (必須與訓練時完全一致) ---
ACTION_MAP = {0: 0, 1: 0, 2: 1, 4: 1, 3: 2, 5: 2}

def get_mapped_action(raw_action):
    return ACTION_MAP.get(raw_action, 0)

# --- (PongTerminationWrapper Class, 保持不變) ---
class PongTerminationWrapper(gym.Wrapper):
    def __init__(self, env, max_score=3, max_steps=2000):
        super().__init__(env)
        self.max_score, self.max_steps = max_score, max_steps
        self.player_score, self.opponent_score, self.current_step = 0, 0, 0
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.player_score, self.opponent_score, self.current_step = 0, 0, 0
        return obs, info
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.current_step += 1
        if reward == 1.0: self.player_score += 1
        elif reward == -1.0: self.opponent_score += 1
        if self.max_score is not None and (self.player_score >= self.max_score or self.opponent_score >= self.max_score): terminated = True
        if self.max_steps is not None and self.current_step >= self.max_steps: truncated = True
        return obs, reward, terminated, truncated, info

# --- 2. 視覺化函式 ---
def plot_reverse_rollout(real_frames_stack, imagined_frames_stack, real_rewards, pred_rewards, step_count):
    """
    real_frames_stack: 包含 [S_t, S_t-1, S_t-2...] 的 Channel 0 (最舊的一幀)
    imagined_frames_stack: 包含 [S_t(Real), Pred_S_t-1, Pred_S_t-2...] 的 Channel 0
    """
    depth = len(real_rewards) # 預測了幾步
    
    # 建立圖表：上排是真實歷史，下排是模型幻想的歷史
    # 順序：最左邊是 "現在" (t)，往右是 "過去" (t-1, t-2...)
    fig, axes = plt.subplots(2, depth + 1, figsize=((depth+1) * 2.5, 5.5))
    
    title = f"Step: {step_count} | History Reconstruction (Left=Now, Right=Past)"
    fig.suptitle(title, fontsize=14)

    # 顯示順序: [Input(t), t-1, t-2, t-3]
    for i in range(depth + 1):
        # --- 真實世界 (Ground Truth) ---
        ax_real = axes[0, i]
        img_real = real_frames_stack[i]
        
        if i == 0:
            ax_real.set_title(f"CURRENT (Real)\nInput State")
            # 畫個框框表示這是輸入
            for spine in ax_real.spines.values(): spine.set_edgecolor('blue'); spine.set_linewidth(2)
        else:
            r = real_rewards[i-1]
            ax_real.set_title(f"PAST (Real) t-{i}\nR: {r:.1f}")
            
        ax_real.imshow(img_real, cmap='gray', vmin=0, vmax=1)
        ax_real.axis('off')

        # --- 模型想像 (Imagination) ---
        ax_pred = axes[1, i]
        img_pred = imagined_frames_stack[i]
        
        if i == 0:
            ax_pred.set_title(f"Source Reference")
        else:
            r_pred = pred_rewards[i-1]
            ax_pred.set_title(f"PREDICTED t-{i}\nPred R: {r_pred:.1f}")
        
        ax_pred.imshow(img_pred, cmap='gray', vmin=0, vmax=1)
        ax_pred.axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.pause(0.1)
    # plt.savefig(f"test_vis/step_{step_count}.png") # 需要存圖可解開
    plt.close(fig)

if __name__ == "__main__":
    # --- 配置 ---
    # 請修改為你實際存放 Checkpoint 的路徑
    CVAE_MODEL_PATH = "checkpoints_reverse_vae_history/best_reverse_model.pth" 
    DQN_MODEL_PATH = "DQN/pong_cnn_model.pth"
    
    LATENT_DIM = 256
    ACTION_DIM = 1
    FRAME_STACK_SIZE = 4
    
    # 測試參數
    ROLLOUT_DEPTH = 6      # 我們要倒推幾步 (對應訓練時的 sequence length)
    NUM_TEST_EPISODES = 2
    VISUALIZE_EVERY_FRAMES = 40 # 每幾幀畫一次圖
    
    # 繪圖設定
    plt.ion() 

    # --- 環境設定 ---
    env = gym.make("ALE/Pong-v5", render_mode="rgb_array") 
    env = AtariPreprocessing(env, grayscale_obs=True, scale_obs=True, frame_skip=1) 
    env = PongTerminationWrapper(env, max_score=5, max_steps=1000)
    env = FrameStackObservation(env, FRAME_STACK_SIZE)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # --- 模型初始化 ---
    cvae_model = ReverseConditionalVAE(
        latent_dim=LATENT_DIM, action_dim=ACTION_DIM,
        in_channels=FRAME_STACK_SIZE, out_channels=FRAME_STACK_SIZE
    ).to(device)
    
    # 如果有 DQN 就用 DQN，沒有就隨機
    dqn_model = CNN_DQN(input_shape=(FRAME_STACK_SIZE, 84, 84), num_actions=env.action_space.n).to(device)

    # --- 載入權重 ---
    if os.path.exists(CVAE_MODEL_PATH):
        checkpoint = torch.load(CVAE_MODEL_PATH, map_location=device)
        # 處理可能的 state_dict key 不匹配問題 (例如多了 'module.' 前綴)
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
            
        cvae_model.load_state_dict(state_dict)
        cvae_model.eval()
        print(f"Successfully loaded Reverse CVAE model from {CVAE_MODEL_PATH}")
    else:
        print(f"Error: CVAE model not found at {CVAE_MODEL_PATH}")
        exit()

    if os.path.exists(DQN_MODEL_PATH):
        dqn_model.load_state_dict(torch.load(DQN_MODEL_PATH, map_location=device))
        dqn_model.eval()
        print(f"Successfully loaded DQN model.")
        mode = "dqn"
    else:
        print("Warning: DQN model not found. Using random actions.")
        mode = "random"

    # --- 主測試迴圈 ---
    for i_episode in range(NUM_TEST_EPISODES):
        print(f"\n--- Episode {i_episode+1}/{NUM_TEST_EPISODES} ---")
        
        # 歷史 Buffer：存單步的 raw action
        # 為什麼要 +5? 因為我們要回溯到 4 步之前的動作來還原最舊幀
        history_buffer = deque(maxlen=ROLLOUT_DEPTH + 10)
        
        state_stack, info = env.reset() # (4, 84, 84)
        
        done = False
        step_count = 0

        while not done:
            # 1. 選擇動作
            state_np = np.array(state_stack)
            action = env.action_space.sample()
            
            # 2. 執行動作
            next_state_stack, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # 3. 紀錄歷史
            # 我們這裡儲存每一個時間點的完整資訊
            history_buffer.append({
                'state': state_np,               # S_t
                'action': action,                # a_t
                'reward': reward,                # r_t
                'next_state': np.array(next_state_stack) # S_{t+1}
            })
            
            state_stack = next_state_stack
            step_count += 1
            
            # --- 4. 進行反向生成測試 ---
            # 條件：歷史資料夠長，且到了視覺化時間點
            # 至少需要 4 (FrameStack offset) + ROLLOUT_DEPTH 步
            if len(history_buffer) > (ROLLOUT_DEPTH + 4) and step_count % VISUALIZE_EVERY_FRAMES == 0:
                
                print(f"Visualize at step {step_count}...")
                
                # 將 deque 轉為 list 以便索引
                hist_list = list(history_buffer)
                
                # 目前的時間點 index
                current_idx = len(hist_list) - 1
                
                # 準備 Ground Truth 用於畫圖
                # 我們要畫: [S_{now}, S_{now-1}, S_{now-2}, S_{now-3}]
                real_frames_vis = []
                real_rewards_vis = []
                
                # 第一張：現在的狀態 (Input)
                # 我們視覺化 Channel 0 (最舊的一幀)，因為那是 VAE 最難生成的
                # 或者是 Channel 3 (最新的一幀)？
                # 為了觀察 "還原效果"，看 Channel 0 最直觀，因為 S_{t} 的 Channel 0 是 S_{t+1} 沒有的。
                current_state_input = hist_list[current_idx]['next_state']
                real_frames_vis.append(current_state_input[0]) # S_{now} 的 Channel 0
                
                for k in range(ROLLOUT_DEPTH):
                    past_idx = current_idx - k
                    state_past = hist_list[past_idx]['state']
                    real_frames_vis.append(state_past[0]) # S_{now-k} 的 Channel 0
                    real_rewards_vis.append(hist_list[past_idx]['reward'])

                # --- 反向推論 ---
                imagined_frames_vis = [current_state_input[0]] # 參考圖
                pred_rewards_vis = []
                
                # 初始輸入：S_{now}
                curr_input_tensor = torch.from_numpy(current_state_input).unsqueeze(0).float().to(device)
                
                with torch.no_grad():
                    for k in range(ROLLOUT_DEPTH):
                        # 關鍵邏輯：選取動作
                        # 我們要從 S_{t} -> S_{t-1}
                        # 根據訓練邏輯 (History Reconstruction)，我們需要造成 S_{t-1} 中最舊幀出現的動作
                        # S_{t-1} 的 Channel 0 是 f_{t-4}
                        # f_{t-4} 是由 a_{t-4} 產生的
                        # current_idx 對應 action a_t
                        # 所以我們需要 action at index: current_idx - k - 3
                        # 驗證: k=0 (第一步), need a_{t-3}? 
                        # 訓練時: buffer [a_{t-3}, a_{t-2}, a_{t-1}, a_t], 取 index 0 -> a_{t-3}
                        # 是的，offset 是 3 (FrameStack 4 - 1)
                        
                        target_action_idx = current_idx - k - 3
                        if target_action_idx < 0:
                            break # 安全檢查
                            
                        raw_action = hist_list[target_action_idx]['action']
                        mapped_a = 3
                        
                        action_tensor = torch.tensor([[mapped_a]], dtype=torch.float32, device=device)
                        
                        # Forward
                        pred_prev_state, pred_reward, _, _ = cvae_model(curr_input_tensor, action_tensor)
                        
                        # 存圖 (取 Channel 0: 我們還原出的歷史畫面)
                        pred_frame = pred_prev_state.squeeze(0)[0].cpu().numpy()
                        imagined_frames_vis.append(pred_frame)
                        pred_rewards_vis.append(pred_reward.item())
                        
                        # Auto-regressive Update
                        curr_input_tensor = pred_prev_state
                
                # 呼叫繪圖
                if len(imagined_frames_vis) == len(real_frames_vis):
                    plot_reverse_rollout(real_frames_vis, imagined_frames_vis, real_rewards_vis, pred_rewards_vis, step_count)

    env.close()
    plt.ioff()
    plt.show()
    print("\nTest finished.")