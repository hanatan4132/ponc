import gymnasium as gym
import numpy as np
import os
import torch
import torch.nn as nn
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation
from trainDDQN import CNN_DQN # 假設這個檔案存在
import ale_py



# --- 環境 & 設定 ---
DATASET_PATH = "pong_dataset_sequential.npz"
DQN_MODEL_PATH = "DQN/pong_cnn_model.pth"
NUM_EPISODES_TO_COLLECT = 100
 # 建議先用少量 episode (例如 5) 測試
MAX_FRAMES_PER_EPISODE = 300000

FRAME_STACK_SIZE = 4
STATE_SHAPE = (FRAME_STACK_SIZE, 84, 84)

class SequentialDataCollector:
    def __init__(self, env, sequence_length, mode="random", dqn_model_path=None):
        self.env = env
        self.mode = mode
        self.sequence_length = sequence_length
        self.dataset = {'states': [], 'actions': [], 'rewards': []}
        
        if self.mode == "dqn":
            # ... (DQN 初始化部分保持不變) ...
            if not dqn_model_path or not os.path.exists(dqn_model_path):
                raise FileNotFoundError(f"DQN model file not found: {dqn_model_path}")
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            num_actions = self.env.action_space.n
            self.dqn_model = CNN_DQN(STATE_SHAPE, num_actions).to(self.device)
            self.dqn_model.load_state_dict(torch.load(dqn_model_path, map_location=self.device))
            self.dqn_model.eval()
            print(f"DQN model loaded from {dqn_model_path} on {self.device}.")

    def _dqn_action(self, state, eps=0.2):
        if np.random.rand() < eps:
            return self.env.action_space.sample()
        with torch.no_grad():
            # state 已經是 float 了，不需要再 np.array()
            state_tensor = torch.from_numpy(state).unsqueeze(0).float().to(self.device)
            q_values = self.dqn_model(state_tensor)
            return q_values.max(1)[1].item()

    def choose_action(self, state):
        if self.mode == "random":
            return self.env.action_space.sample()
        elif self.mode == "dqn":
            return self._dqn_action(state)

    def collect_episode(self, max_frames):
        state, info = self.env.reset()
        done = False
        frame_count = 0
        total_reward = 0
        episode_transitions = []

        while not done and frame_count < max_frames:
            # <<< 關鍵修正點 1: 在 choose_action 前強制轉換 >>>
            # 由於 env.step() 返回的 state 可能是 LazyFrames，我們在這裡就把它變成真正的 numpy array
            state_np = np.array(state)
            
            action = self.choose_action(state_np)
            next_state, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            
            scaled_reward = reward * 10
            
            # <<< 關鍵修正點 2: 將 next_state 也立即轉換 >>>
            next_state_np = np.array(next_state)
            
            # 現在 state_np 和 next_state_np 都是確定的 float32 numpy 陣列
            episode_transitions.append((state_np, action, scaled_reward, next_state_np))
            
            state = next_state
            frame_count += 1
            total_reward += reward

        print(f"Episode finished. Total Reward: {total_reward}, frames: {frame_count}")
        
        if len(episode_transitions) >= self.sequence_length:
            print(f"Processing {len(episode_transitions)} transitions...")
            KEEP_BORING_PROB = 0.3
            for i in range(len(episode_transitions) - self.sequence_length + 1):
                sequence = episode_transitions[i : i + self.sequence_length]
                rewards_in_seq = [t[2] for t in sequence]
                is_interesting = any(r != 0 for r in rewards_in_seq)

                if is_interesting or (np.random.rand() < KEEP_BORING_PROB):
                    states_seq = [t[0] for t in sequence] + [sequence[-1][3]]
                    actions_seq = [t[1] for t in sequence]
                    self.dataset['states'].append(states_seq)
                    self.dataset['actions'].append(actions_seq)
                    self.dataset['rewards'].append(rewards_in_seq)

    def save_data(self, path):
        if not self.dataset['actions']:
            print("No new data collected. Skipping save.")
            return

        # ... (統計部分保持不變) ...
        non_zero_reward_count = sum(1 for r_seq in self.dataset['rewards'] if any(r != 0 for r in r_seq))
        total_sequences = len(self.dataset['actions'])
        zero_reward_count = total_sequences - non_zero_reward_count
        print("\n--- Data Collection Summary ---")
        if total_sequences > 0:
            print(f"Newly Collected Sequences: {total_sequences} ({non_zero_reward_count} interesting, {zero_reward_count} boring)")
        
        # <<< 關鍵修正點 3: 儲存時使用 float32 >>>
        new_data = {
            'states': np.array(self.dataset['states'], dtype=np.float32),
            'actions': np.array(self.dataset['actions'], dtype=np.int8),
            'rewards': np.array(self.dataset['rewards'], dtype=np.float32)
        }
        
        self.dataset = {key: [] for key in self.dataset}

        if os.path.exists(path):
            with np.load(path) as old_data:
                final_data = {key: np.concatenate([old_data[key], new_data[key]]) for key in new_data.keys()}
                print("Merged new data with existing dataset.")
        else:
            final_data = new_data
            print("Creating new dataset file.")

        np.savez_compressed(path, **final_data)
        print(f"Dataset saved to {path}.")
        for key, value in final_data.items():
            print(f"  - Final {key} shape: {value.shape}, dtype: {value.dtype}")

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
# --- 主執行區塊 ---
if __name__ == '__main__':
    # <<< 關鍵修正點 4: 使用與你原始碼完全相同的環境設置 >>>
    env = gym.make("ALE/Pong-v5", render_mode=None) # 收集時不需 render
    env = AtariPreprocessing(env, grayscale_obs=True, scale_obs=True, frame_skip=1)
    env = PongTerminationWrapper(env, max_score=10, max_steps=1500)
    env = FrameStackObservation(env, 4)

    # ... (後續選擇模式、設定序列長度、執行迴圈的部分保持不變) ...
    mode = input("Choose mode (dqn/random): ").strip().lower()
    sequence_length = int(input("Enter sequence length: ").strip())

    collector = SequentialDataCollector(env, sequence_length=sequence_length, mode=mode, dqn_model_path=DQN_MODEL_PATH)

    try:
        for i in range(NUM_EPISODES_TO_COLLECT):
            print(f"\n--- Starting Episode {i + 1}/{NUM_EPISODES_TO_COLLECT} ---")
            collector.collect_episode(MAX_FRAMES_PER_EPISODE)
    finally:
        collector.save_data(DATASET_PATH)
        env.close()