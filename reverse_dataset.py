import gymnasium as gym
import numpy as np
import os
import torch
import torch.nn as nn
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation
from collections import deque # <<< 新增：引入 deque 用於高效處理歷史紀錄
import ale_py
from trainDDQN import CNN_DQN # 假設這個檔案存在

# --- 環境 & 設定 ---
DATASET_PATH = "pong_dataset_reverse_sequential.npz"
DQN_MODEL_PATH = "DQN/pong_cnn_model.pth"
NUM_EPISODES_TO_COLLECT = 100 # 建議先用少量 episode (例如 5) 測試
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
            if not dqn_model_path or not os.path.exists(dqn_model_path):
                # 如果找不到預訓練模型，建立一個假的模型檔以便程式執行
                print(f"Warning: DQN model not found at {dqn_model_path}. A dummy model will be created.")
                if not os.path.exists("DQN"):
                    os.makedirs("DQN")
                num_actions = self.env.action_space.n
                dummy_model = CNN_DQN(STATE_SHAPE, num_actions)
                torch.save(dummy_model.state_dict(), dqn_model_path)
                print(f"Dummy model saved to {dqn_model_path}.")

            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            num_actions = self.env.action_space.n
            self.dqn_model = CNN_DQN(STATE_SHAPE, num_actions).to(self.device)
            self.dqn_model.load_state_dict(torch.load(dqn_model_path, map_location=self.device))
            self.dqn_model.eval()
            print(f"DQN model loaded from {dqn_model_path} on {self.device}.")

    def _dqn_action(self, state, eps=0.3):
        if np.random.rand() < eps:
            return self.env.action_space.sample()
        with torch.no_grad():
            state_tensor = torch.from_numpy(state).unsqueeze(0).float().to(self.device)
            q_values = self.dqn_model(state_tensor)
            return q_values.max(1)[1].item()

    def choose_action(self, state):
        if self.mode == "random":
            return self.env.action_space.sample()
        elif self.mode == "dqn":
            return self._dqn_action(state)

    # =================================================================================
    # <<< 核心修改區塊 >>>
    # =================================================================================
    def collect_episode(self, max_frames):
        state, info = self.env.reset()
        done = False
        frame_count = 0
        total_reward = 0
        episode_transitions = []

        # 初始化 buffers，用於儲存最近4幀的動作和獎勵歷史
        # 初始狀態用 0 填充
        action_buffer = deque([0] * FRAME_STACK_SIZE, maxlen=FRAME_STACK_SIZE)
        reward_buffer = deque([0.0] * FRAME_STACK_SIZE, maxlen=FRAME_STACK_SIZE)

        while not done and frame_count < max_frames:
            state_np = np.array(state)
            
            action = self.choose_action(state_np)
            next_state, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            
            scaled_reward = reward * 10
            
            next_state_np = np.array(next_state)
            
            # 將當前的 action 和 reward 加入 buffer
            # buffer 會自動移除最舊的紀錄
            action_buffer.append(action)
            reward_buffer.append(scaled_reward)
            
            # 儲存 (state, 歷史動作, 歷史獎勵, next_state)
            # 這裡的 state_np (S_t) 會對應到包含最新 action (a_t) 和 reward (r_t) 的歷史紀錄
            episode_transitions.append((state_np, list(action_buffer), list(reward_buffer), next_state_np))
            
            state = next_state
            frame_count += 1
            total_reward += reward

        print(f"Episode finished. Total Reward: {total_reward}, frames: {frame_count}")
        
        if len(episode_transitions) >= self.sequence_length:
            print(f"Processing {len(episode_transitions)} transitions into {len(episode_transitions) - self.sequence_length + 1} sequences...")
            KEEP_BORING_PROB = 0.5

            for i in range(len(episode_transitions) - self.sequence_length + 1):
                sequence = episode_transitions[i : i + self.sequence_length]
                
                # rewards_in_seq 現在是 list of lists, e.g., [[r1,r2,r3,r4], [r2,r3,r4,r5], ...]
                rewards_in_seq = [t[2] for t in sequence]
                
                # 判斷序列是否「有趣」：檢查序列中任何一步的「最新」獎勵是否不為零
                is_interesting = any(r_list[-1] != 0 for r_list in rewards_in_seq)

                if is_interesting or (np.random.rand() < KEEP_BORING_PROB):
                    # sequence[-1][3] 是序列中最後一個元素的 next_state
                    states_seq = [t[0] for t in sequence] + [sequence[-1][3]]
                    actions_seq = [t[1] for t in sequence]
                    
                    # rewards_in_seq 已在上面提取
                    
                    self.dataset['states'].append(states_seq)
                    self.dataset['actions'].append(actions_seq)
                    self.dataset['rewards'].append(rewards_in_seq)

    def save_data(self, path):
        if not self.dataset['actions']:
            print("No new data collected. Skipping save.")
            return

        non_zero_reward_count = sum(1 for r_seq in self.dataset['rewards'] if any(r_list[-1] != 0 for r_list in r_seq))
        total_sequences = len(self.dataset['actions'])
        zero_reward_count = total_sequences - non_zero_reward_count
        print("\n--- Data Collection Summary ---")
        if total_sequences > 0:
            print(f"Newly Collected Sequences: {total_sequences} ({non_zero_reward_count} interesting, {zero_reward_count} boring)")
        
        # 轉換為 Numpy 陣列，Numpy 會自動處理巢狀結構
        new_data = {
            'states': np.array(self.dataset['states'], dtype=np.float32),
            'actions': np.array(self.dataset['actions'], dtype=np.int8),
            'rewards': np.array(self.dataset['rewards'], dtype=np.float32)
        }
        
        # 清空記憶體中的 dataset
        self.dataset = {key: [] for key in self.dataset}

        if os.path.exists(path):
            with np.load(path) as old_data:
                # 確保舊資料的 key 都存在於新資料中，以避免合併錯誤
                valid_keys = [key for key in new_data.keys() if key in old_data]
                final_data = {key: np.concatenate([old_data[key], new_data[key]]) for key in valid_keys}
                print("Merged new data with existing dataset.")
        else:
            final_data = new_data
            print("Creating new dataset file.")

        np.savez_compressed(path, **final_data)
        print(f"Dataset saved to {path}.")
        for key, value in final_data.items():
            print(f"  - Final {key} shape: {value.shape}, dtype: {value.dtype}")

class PongTerminationWrapper(gym.Wrapper):
    def __init__(self, env, max_score=3, max_steps=2000):
        super().__init__(env)
        self.max_score = max_score
        self.max_steps = max_steps
        self.player_score = 0
        self.opponent_score = 0
        self.current_step = 0
        print(f"PongTerminationWrapper enabled: max_score={self.max_score}, max_steps={self.max_steps}")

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

# --- 主執行區塊 ---
if __name__ == '__main__':
    env = gym.make("ALE/Pong-v5", render_mode=None)
    env = AtariPreprocessing(env, grayscale_obs=True, scale_obs=True, frame_skip=1)
    env = PongTerminationWrapper(env, max_score=10, max_steps=1500)
    env = FrameStackObservation(env, FRAME_STACK_SIZE)

    mode = input("Choose mode (dqn/random): ").strip().lower()
    if mode not in ["dqn", "random"]:
        mode = "random"
        print(f"Invalid mode selected, defaulting to '{mode}'.")
        
    sequence_length_str = input("Enter sequence length (e.g., 10): ").strip()
    try:
        sequence_length = int(sequence_length_str)
    except ValueError:
        sequence_length = 3
        print(f"Invalid input, defaulting to sequence_length={sequence_length}.")


    collector = SequentialDataCollector(env, sequence_length=sequence_length, mode=mode, dqn_model_path=DQN_MODEL_PATH)

    try:
        for i in range(NUM_EPISODES_TO_COLLECT):
            print(f"\n--- Starting Episode {i + 1}/{NUM_EPISODES_TO_COLLECT} ---")
            collector.collect_episode(MAX_FRAMES_PER_EPISODE)
    finally:
        collector.save_data(DATASET_PATH)
        env.close()