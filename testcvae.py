import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import torch
import os
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation
import ale_py
from gymnasium.spaces import Discrete

    
from cVAEIMPOROVE import ConditionalVAE_Lite 
from trainDDQN import CNN_DQN # 假設 DQN 模型定義在這裡
class RestrictActionWrapper(gym.Wrapper):
    def __init__(self, env, valid_actions):
        super().__init__(env)
        self._valid_actions = valid_actions
        self.action_space = Discrete(len(self._valid_actions))

    def step(self, action):
        real_action = self._valid_actions[action]
        return self.env.step(real_action)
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
def plot_rollout_comparison(real_states, imagined_states, real_rewards, imagined_rewards, start_step, action):
    """
    新版可視化函式，用於對比真實與想像的狀態序列。
    """
    rollout_depth = len(imagined_states) - 1 # 減去初始狀態
    
    # 創建一個 2x(Rollout深度+1) 的網格
    fig, axes = plt.subplots(2, 1 + rollout_depth, figsize=((1 + rollout_depth) * 3, 6.5))
    
    imagined_reward_sum = sum(imagined_rewards)
    real_reward_sum = sum(real_rewards)
    
    title = (f"Step: {start_step} | Action Plan: Always '{action}'\n"
             f"Real Reward Sum: {real_reward_sum:.3f} | Imagined Reward Sum: {imagined_reward_sum:.3f}")
    fig.suptitle(title, fontsize=16)

    for i in range(1 + rollout_depth):
        # --- 第一排: 真實世界 ---
        real_ax = axes[0, i]
        # 取每個 state stack 的最新一幀來顯示
        real_frame = real_states[i][-1] 
        real_ax.imshow(real_frame, cmap='gray', vmin=0, vmax=1)
        real_ax.axis('off')
        if i == 0:
            real_ax.set_title(f"REAL s_t")
        else:
            real_ax.set_title(f"REAL s_{'t+'+str(i)}\nR: {real_rewards[i-1]:.2f}")

        # --- 第二排: 想像世界 ---
        imagined_ax = axes[1, i]
        imagined_frame = imagined_states[i][-1]
        imagined_ax.imshow(imagined_frame, cmap='gray', vmin=0, vmax=1)
        imagined_ax.axis('off')
        if i == 0:
            imagined_ax.set_title(f"IMAGINED s_t")
        else:
            imagined_ax.set_title(f"IMAGINED s_{'t+'+str(i)}\nR: {imagined_rewards[i-1]:.2f}")

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.pause(0.1) # 使用 pause 替代 show，避免阻塞
    plt.close(fig) # 顯示後立即關閉，防止視窗堆積


if __name__ == "__main__":
    # --- 配置 ---
    CVAE_MODEL_PATH = "checkpoints_vae_sequential/best_sequential023.pth"
    DQN_MODEL_PATH = "DQN/pong_cnn_model.pth"
    
    LATENT_DIM = 256  # 必須與你訓練時使用的 latent_dim 完全一致
    ROLLOUT_DEPTH = 5 # 你想讓模型「想像」未來多少步
    NUM_TEST_EPISODES = 5
    
    plt.ion() # 開啟 Matplotlib 互動模式
    VALID_PONG_ACTIONS = [0, 2, 3]
    # --- 環境設定 (必須與訓練時完全一致) ---
    env = gym.make("ALE/Pong-v5", render_mode="human") # 使用 human 模式可以看到真實的遊戲畫面
    env = AtariPreprocessing(env, grayscale_obs=True, scale_obs=True, frame_skip=1)
    env = PongTerminationWrapper(env, max_score=10, max_steps=1500)
    #env = RestrictActionWrapper(env, VALID_PONG_ACTIONS)
    env = FrameStackObservation(env, 4)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # --- 模型初始化 ---
    # CVAE
    cvae_model = ConditionalVAE_Lite(latent_dim=LATENT_DIM, action_dim=1, in_channels=4, out_channels=4).to(device)
    
    # DQN
    state_shape=(4, 84, 84)
    dqn_model = CNN_DQN(state_shape, num_actions=env.action_space.n).to(device)

    # --- 模型載入 ---
    # CVAE
    if not os.path.exists(CVAE_MODEL_PATH):
        raise FileNotFoundError(f"CVAE model not found at: {CVAE_MODEL_PATH}")
    checkpoint_cvae = torch.load(CVAE_MODEL_PATH, map_location=device)
    cvae_model.load_state_dict(checkpoint_cvae['model_state_dict'])
    cvae_model.eval()
    print(f"Successfully loaded CVAE model: {CVAE_MODEL_PATH}")

    # DQN
    if not os.path.exists(DQN_MODEL_PATH):
        raise FileNotFoundError(f"DQN model not found at: {DQN_MODEL_PATH}")
    dqn_model.load_state_dict(torch.load(DQN_MODEL_PATH, map_location=device))
    dqn_model.eval()
    print(f"Successfully loaded DQN model: {DQN_MODEL_PATH}")

    # --- 主測試迴圈 ---
    for i_episode in range(NUM_TEST_EPISODES):
        print(f"\n--- Episode {i_episode+1}/{NUM_TEST_EPISODES} ---")
        state, info = env.reset()
        done = False
        step_count = 0
        paint = False
        while not done:
            state_np = np.array(state, dtype=np.float32)
            
            # 1. DQN 選擇一個動作 (這個動作將被用於整個 rollout)
            with torch.no_grad():
                state_tensor = torch.from_numpy(state_np).unsqueeze(0).to(device)
                q_values = dqn_model(state_tensor)
                action_to_plan = q_values.max(1)[1].item()
                if action_to_plan==1:
                    action_to_p = 0
                if action_to_plan==4:
                    action_to_p = 1
                if action_to_plan==5:
                    action_to_p = 2
                if action_to_plan==0:
                    action_to_p = 0
                if action_to_plan==2:
                    action_to_p = 1
                if action_to_plan==3:
                    action_to_p = 2
                action_tensor = torch.tensor([[action_to_p]], dtype=torch.float32).to(device)

            # 2. CVAE "想像" 未來 N 步
            imagined_states = [state_np]
            imagined_rewards = []
            
            # 將 NumPy 狀態轉換為 Tensor 以開始想像
            current_imagined_state_tensor = state_tensor
            
            with torch.no_grad():
                for _ in range(ROLLOUT_DEPTH):
                    # 預測下一個完整的狀態和獎勵
                    pred_next_state_tensor, pred_reward_tensor, _, _ = cvae_model(current_imagined_state_tensor, action_tensor)
                    
                    # 記錄想像的結果
                    imagined_states.append(pred_next_state_tensor.squeeze().cpu().numpy())
                    imagined_rewards.append(pred_reward_tensor.item())
                    
                    # *** 核心邏輯: 上一步的輸出直接成為下一步的輸入 ***
                    current_imagined_state_tensor = pred_next_state_tensor

            # 3. 在真實環境中執行 N 步以獲得 "Ground Truth"
            real_states = [state_np]
            real_rewards = []
            temp_env_state = state # 備份當前的真實狀態
            
            for _ in range(ROLLOUT_DEPTH):
                next_state, reward, terminated, truncated, _ = env.step(action_to_plan)
                real_states.append(np.array(next_state))
                real_rewards.append(reward)
                if reward==0:
                    paint = True
                if terminated or truncated:
                    done = True
                    break
            if paint:
                # 4. 可視化比較
                plot_rollout_comparison(
                    real_states, imagined_states,
                    real_rewards, imagined_rewards,
                    step_count, action_to_plan
                )
                paint = False
            # 5. 更新真實環境的狀態為 rollout 之後的狀態
            # 在這個簡化版測試中，我們只執行一步，以產生流暢的遊戲畫面
            state, _, terminated, truncated, _ = env.step(action_to_plan)
            done = terminated or truncated
            
            step_count += 1
            if step_count > 1000: # 防止無限迴圈
                break

    env.close()
    plt.ioff()
    plt.close('all')
    print("\nTest finished.")