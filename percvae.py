# merged_per_cvae.py
# 合併 PER_DDQN 與 CVAE 的訓練流程
# 使用說明：
# - 與原本兩個檔案放在同一個資料夾
# - 執行 python merged_per_cvae.py

import os
import time
import math
import random
import re
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# 匯入你原本的 CVAE 與 loss function
# (假設 cVAEIMPOROVE.py 跟本檔同目錄)
from cVAEIMPOROVE import ConditionalVAE_Lite, vae_loss_function
# 匯入 per 的 Agent 與 replay buffer（或直接複製 class）
# 為簡潔起見，我會從 per.py 匯入 DDQNAgent 與 PrioritizedReplayBuffer 若你把 per.py 放同目錄
from per import DDQNAgent, PrioritizedReplayBuffer, CNN_DQN, PongTerminationWrapper

import gymnasium as gym
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation

# ---------- 工具函式 ----------
def sanitize_filename(name): 
    return re.sub(r'[\\/*?:"<>|]', "_", name)

def last_frame_from_stack(arr):
    # arr shape: (4, H, W) 灰階 frame stack -> 取最後一幀 -> (H, W)
    return arr[-1]

# 將 single frame (H,W) 轉為 tensor (1,H,W) float normalized [0,1]
def frame_to_tensor(frame_np, device):
    t = torch.from_numpy(frame_np).unsqueeze(0).float().to(device)
    return t

# 建立 CVAE training batch from PER samples
def build_cvae_batch_from_transitions(transitions, device):
    """
    transitions: list of (state_np, action, reward, next_state_np, done)
    Returns:
      input_stacks: tensor (B, 2, H, W)
      actions: tensor (B, 1)
      rewards: tensor (B, 1)
      target_frames: tensor (B, 1, H, W)
    注意：採用 last frame mapping（詳見 repo 註解）
    """
    input_stacks = []
    actions = []
    rewards = []
    target_frames = []
    for (s, a, r, s_next, done) in transitions:
        # s: (4,H,W)
        f_t = last_frame_from_stack(s)         # (H,W)
        f_t1 = last_frame_from_stack(s_next)   # (H,W) (用 next 的 last frame 當作 s_t+1)
        input_stack = np.stack([f_t, f_t1], axis=0)  # (2,H,W)
        target = f_t1  # 我們以 next 的 last_frame 當作 target (單通道)
        input_stacks.append(input_stack)
        actions.append([float(a)])
        rewards.append([float(r)])
        target_frames.append(target)

    input_stacks = torch.from_numpy(np.array(input_stacks)).float().to(device) / 255.0
    actions = torch.tensor(np.array(actions), dtype=torch.float32).to(device)
    rewards = torch.tensor(np.array(rewards), dtype=torch.float32).to(device)
    target_frames = torch.from_numpy(np.array(target_frames)).unsqueeze(1).float().to(device) / 255.0

    return input_stacks, actions, rewards, target_frames

# ---------- 超參數（可以再依需求調整） ----------
TOTAL_TIMESTEPS = 2_000_000          # 總訓練步數 (較小的預設)
GAMMA = 0.99
EPS_START = 1.0; EPS_END = 0.05; EPS_DECAY = 100_000
TARGET_UPDATE_FREQ = 2000
LEARNING_STARTS = 10000
TRAIN_EVERY = 4

PER_ALPHA = 0.6; PER_BETA = 0.4

# Replay buffer / agent hyperparams (與 per.py 保持相容)
BUFFER_CAPACITY = 20000
BATCH_SIZE = 64
LEARNING_RATE = 1e-4

# ---------- CVAE 相關超參數 ----------
CVAE_LATENT_DIM = 256
CVAE_ACTION_DIM = 1
CVAE_LR = 2e-4
CVAE_BATCH_FROM_PER = 64   # 從 replay buffer 抽樣多少筆餵 CVAE（建議等於 DQN batch）
CVAE_TRAIN_STEPS_PER_CALL = 1  # 每次從 buffer 抽 batch 時做幾個 optimizer steps
cvae_save_interval_steps = 20000  # 每隔多少 agent steps 儲存一次 CVAE 模型
cvae_beta = 0.8
cvae_loss_type = 'mse'  # 'bce' or 'mse'
cvae_save_dir = "checkpoints_cvae_from_per"
os.makedirs(cvae_save_dir, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ---------- 初始化環境與 agent ----------
env = gym.make("ALE/Pong-v5")
env = AtariPreprocessing(env, grayscale_obs=True, scale_obs=True, frame_skip=1)
env = FrameStackObservation(env, 4)
env = PongTerminationWrapper(env, max_score=10, max_steps=1500)

agent = DDQNAgent(
    env, state_shape=(4, 84, 84),
    buffer_capacity=BUFFER_CAPACITY, batch_size=BATCH_SIZE,
    gamma=GAMMA, eps_start=EPS_START, eps_end=EPS_END, eps_decay=EPS_DECAY,
    lr=LEARNING_RATE, alpha=PER_ALPHA, beta=PER_BETA
)

# ---------- 初始化 CVAE 與 optimizer ----------
cvae = ConditionalVAE_Lite(latent_dim=CVAE_LATENT_DIM, action_dim=CVAE_ACTION_DIM, in_channels=2, out_channels=1).to(device)
cvae_optimizer = optim.Adam(cvae.parameters(), lr=CVAE_LR)

# 若想用 learning rate scheduler，可以在此加入

# ---------- 訓練主迴圈（整合） ----------
state, info = env.reset()
episode_reward = 0.0
total_steps = 0
episode_num = 0

# 用於 periodic saving與簡易平均 loss 計算
cvae_loss_accum = 0.0
cvae_loss_count = 0

print("=== Start training merged PER + CVAE ===")
start_time = time.time()

for step in range(1, TOTAL_TIMESTEPS + 1):
    total_steps = step
    state_np = np.array(state, dtype=np.float32)
    action = agent.select_action(state_np)
    next_state, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    next_state_np = np.array(next_state, dtype=np.float32)

    agent.store_experience(state_np, action, reward, next_state_np, done)

    # DQN 訓練
    if total_steps >= LEARNING_STARTS and total_steps % TRAIN_EVERY == 0:
        agent.train()

    # target update
    if total_steps > LEARNING_STARTS and total_steps % TARGET_UPDATE_FREQ == 0:
        agent.update_target_network()

    # --- CVAE training: 以固定機率或條件從 replay buffer 抽 batch 來訓練 CVAE ---
    # 這裡採用每次 agent.train() 後也嘗試觸發一次 CVAE 訓練（若 buffer 足夠）
    if episode_num >= 500 and (total_steps % (TRAIN_EVERY * 1) == 0):
        # 從 replay buffer 隨機抽樣 CVAE_BATCH_FROM_PER 筆（使用 replay_buffer.sample）
        # replay_buffer.sample 需要 batch size；但它回傳 (samples, indices, weights)
        sampled, _, _ = agent.replay_buffer.sample(CVAE_BATCH_FROM_PER)
        # sampled 是 list of transitions (state_np, action, reward, next_state_np, done)
        input_stacks, actions, rewards, target_frames = build_cvae_batch_from_transitions(sampled, device)
        # forward + loss
        cvae.train()
        for _ in range(CVAE_TRAIN_STEPS_PER_CALL):
            cvae_optimizer.zero_grad()
            pred_frames, pred_rewards, mu, log_var = cvae(input_stacks, actions)
            loss, screen_loss, reward_loss, kld = vae_loss_function(pred_frames, target_frames, pred_rewards, rewards, mu, log_var, cvae_beta, cvae_loss_type)
            loss_per_item = loss / input_stacks.size(0)
            loss_per_item.backward()
            cvae_optimizer.step()
            cvae_loss_accum += loss_per_item.item()
            cvae_loss_count += 1

    state = next_state
    episode_reward += reward

    if done:
        episode_num += 1
        # 印出一些資訊（每若干回合）
        if episode_num % 10 == 0:
            elapsed = time.time() - start_time
            avg_cvae_loss = (cvae_loss_accum / cvae_loss_count) if cvae_loss_count > 0 else float('nan')
            print(f"[Step {total_steps}] Episode {episode_num} finished. Last epi rew: {episode_reward:.2f} | EPS: {agent.current_epsilon:.4f} | Elapsed: {elapsed:.1f}s | CVAE avg loss: {avg_cvae_loss:.4f}")
        state, info = env.reset()
        episode_reward = 0.0

    # CVAE 定期儲存（根據步數）
    if total_steps % cvae_save_interval_steps == 0 and cvae_loss_count > 0:
        avg_loss = cvae_loss_accum / max(1, cvae_loss_count)
        filename = f"cvae_step_{total_steps}_loss_{avg_loss:.4f}.pth"
        filename = sanitize_filename(filename)
        save_path = os.path.join(cvae_save_dir, filename)
        torch.save({
            'step': total_steps,
            'model_state_dict': cvae.state_dict(),
            'optimizer_state_dict': cvae_optimizer.state_dict(),
            'avg_recent_loss': avg_loss,
        }, save_path)
        print(f"📦 CVAE saved at step {total_steps} -> {save_path} (avg loss: {avg_loss:.4f})")
        # 儲存後重置累計（避免數值越累越大）
        cvae_loss_accum = 0.0
        cvae_loss_count = 0

# 訓練結束
env.close()
print("=== Training finished ===")
