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
# --- 1. Import VAE and DQN Models ---
# Using the VAE and DQN architectures from the original Dynacvae.py
from cVAEIMPOROVE import ConditionalVAE_Lite

class CNN_DQN(nn.Module):
    def __init__(self, input_shape, num_actions):
        super(CNN_DQN, self).__init__()
        self.input_channels = input_shape[0]
        self.conv_layers = nn.Sequential(
            nn.Conv2d(self.input_channels, 32, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU()
        )
        with torch.no_grad():
            dummy_input = torch.zeros(1, *input_shape)
            conv_output_size = self.conv_layers(dummy_input).view(1, -1).size(1)
        self.fc_layers = nn.Sequential(
            nn.Linear(conv_output_size, 512), nn.ReLU(),
            nn.Linear(512, num_actions)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        return self.fc_layers(x)

# --- 2. VAE World Model ---
class WorldModel:
    def __init__(self, model_path, device):
        self.device = device
        # This VAE is designed for Pong's 84x84 input and predicts a single next frame
        self.vae_model = ConditionalVAE_Lite(in_channels=2, out_channels=1, latent_dim=128).to(device)
        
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

    def predict_batch(self, state_batch, action_batch):
        """
        Uses the VAE to predict the next frame and reward for a batch of experiences.
        
        Args:
            state_batch (torch.Tensor): Batch of current states, shape (B, 4, 84, 84)
            action_batch (torch.Tensor): Batch of actions, shape (B, 1)
        
        Returns:
            pred_next_frames (torch.Tensor): Predicted next frames, shape (B, 1, 84, 84)
            pred_rewards (torch.Tensor): Predicted rewards, shape (B, 1)
        """
        self.vae_model.eval()
        with torch.no_grad():
            # Extract the last two frames (t-1 and t) to feed into the VAE
            vae_input = state_batch[:, -2:, :, :]
            pred_next_frames, pred_rewards, _, _ = self.vae_model(vae_input, action_batch)
        return pred_next_frames, pred_rewards


# --- 3. Agent and Replay Buffers ---
class CuriosityAgent:
    def __init__(self, input_shape, num_actions, gamma, lr):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_actions, self.gamma = num_actions, gamma
        
        self.policy_net = CNN_DQN(input_shape, num_actions).to(self.device)
        self.target_net = CNN_DQN(input_shape, num_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)

    def select_action(self, state, epsilon):
        if random.random() > epsilon:
            with torch.no_grad():
                state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
                return self.policy_net(state_tensor).max(1)[1].item()
        else:
            return random.randrange(self.num_actions)

    def update_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

class ReplayBuffer:
    def __init__(self, capacity): 
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done): 
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        states, actions, rewards, next_states, dones = zip(*random.sample(self.buffer, batch_size))
        return np.array(states, dtype=np.float32), np.array(actions), np.array(rewards), np.array(next_states, dtype=np.float32), np.array(dones)
    
    def __len__(self): 
        return len(self.buffer)

class GenerateReplayBuffer(ReplayBuffer):
    # This buffer is for generated experiences (s, a, r_intrinsic, s'_pred, done=False)
    pass

# --- 4. Custom Environment Wrapper and Helper Functions ---
class PongTerminationWrapper(gym.Wrapper):
    def __init__(self, env, max_score=10, max_steps=2000):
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
        
        if self.max_score is not None and (self.player_score >= self.max_score or self.opponent_score >= self.max_score):
            terminated = True
        if self.max_steps is not None and self.current_step >= self.max_steps:
            truncated = True
        return obs, reward, terminated, truncated, info

def sanitize_filename(name): 
    return re.sub(r'[\\/*?:"<>|]', "_", name)

def save_experiment_results(mean_scores, std_scores, filename_prefix="experiment"):
    result = {"mean": mean_scores.tolist(), "std": std_scores.tolist()}
    output_dir = "experiment_results_curiosity_pong"
    os.makedirs(output_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = f"{output_dir}/{filename_prefix}_{timestamp}.json"
    with open(filename, "w") as f: 
        json.dump(result, f, indent=2)
    print(f"✅ Experiment results saved to {filename}")
    return output_dir, f"{filename_prefix}_{timestamp}"

def plot_avg_rewards(avg_rewards_list, exp_name):
    plt.figure(1, figsize=(10, 5)); plt.clf()
    plt.title(f"Training... ({exp_name})"); plt.xlabel("Episode Block (x10)"); plt.ylabel("Average Reward")
    x_ticks = [(i + 1) * 10 for i in range(len(avg_rewards_list))]
    plt.plot(x_ticks, avg_rewards_list, marker='o', linestyle='-'); plt.grid(True); plt.pause(0.001)
# --- 5. Core Curiosity Experiment Function for Pong ---
def run_curiosity_pong_experiment(exp_name, world_model, plot_freq=50, averaging_window=10):
    # --- Environment Setup ---
    env = gym.make("ALE/Pong-v5", frameskip=1)
    env = AtariPreprocessing(env, grayscale_obs=True, scale_obs=True, frame_skip=4)
    env = PongTerminationWrapper(env, max_score=10, max_steps=1500)
    env = FrameStackObservation(env, 4)
    
    # --- Agent and Buffers Initialization ---
    input_shape = (STACK_SIZE, 84, 84)
    agent = CuriosityAgent(input_shape, env.action_space.n, GAMMA, LEARNING_RATE)
    
    real_memory = ReplayBuffer(BUFFER_SIZE)
    Dg = GenerateReplayBuffer(DG_CAPACITY) # Buffer for generated experiences
    
    # --- Tracking and Logging ---
    averaged_scores = []
    temp_scores_window = []
    epsilon = EPSILON_START
    total_steps = 0
    
    for episode in range(1, TOTAL_EPISODES + 1):
        state, _ = env.reset()
        state_np = np.array(state, dtype=np.float32)
        
        episode_score = 0
        done = False
        
        while not done:
            # 1. Real Interaction with Environment
            action = agent.select_action(state_np, epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            next_state_np = np.array(next_state, dtype=np.float32)
            
            # Store real experience in the primary buffer 'D'
            real_memory.push(state_np, action, reward, next_state_np, done)
            
            state_np = next_state_np
            episode_score += reward
            total_steps += 1

            # 2. Generate Curiosity-driven Experience
            # If real_memory has enough samples, generate a batch of virtual experiences
            if len(real_memory) >= BATCH_SIZE_REAL:
                s_batch, a_batch, r_batch, s_next_batch, _ = real_memory.sample(BATCH_SIZE_REAL)
                
                s_batch_t = torch.FloatTensor(s_batch).to(agent.device)
                a_batch_t = torch.LongTensor(a_batch).unsqueeze(1).to(agent.device)

                # Use world model to predict next frame and reward
                pred_frames_batch_t, pred_rewards_batch_t = world_model.predict_batch(s_batch_t, a_batch_t)
                
                pred_frames_np = pred_frames_batch_t.cpu().numpy()
                pred_rewards_np = pred_rewards_batch_t.cpu().numpy().squeeze(1)
                
                # Get the actual next frame (the last frame in the s_next_batch stack)
                actual_next_frames_np = s_next_batch[:, -1:, :, :]

                # Calculate prediction error (e_t) and intrinsic reward for each sample in the batch
                for i in range(len(s_batch)):
                    frame_mse = np.mean((pred_frames_np[i] - actual_next_frames_np[i])**2)
                    reward_mse = (pred_rewards_np[i] - r_batch[i])**2
                    e_t_sample = 0.5 * (frame_mse + reward_mse)

                    # Intrinsic reward = predicted reward + beta * error
                    r_prime = float(pred_rewards_np[i])
                    r_with_intrinsic = r_prime + BETA_INTRINSIC * float(e_t_sample) # Use signed reward

                    # Construct the predicted next state stack
                    # Roll the original state and append the predicted frame
                    pred_s_next_np = np.roll(s_batch[i], -1, axis=0)
                    pred_s_next_np[-1, :, :] = pred_frames_np[i].squeeze()

                    # Store the generated experience in Dg
                    Dg.push(s_batch[i], int(a_batch[i]), r_with_intrinsic, pred_s_next_np, False)


            # 3. DQN Training with Mixed Minibatch
            if len(real_memory) + len(Dg) >= MINIBATCH_M and total_steps > LEARNING_STARTS and total_steps % 4 ==0:
                num_from_Dg = int(MINIBATCH_M * PROPORTION_G)
                num_from_D = MINIBATCH_M - num_from_Dg

                s_b, a_b, r_b, s_n_b, d_b = [], [], [], [], []

                # Sample from real buffer D
                if num_from_D > 0 and len(real_memory) >= num_from_D:
                    s, a, r, sn, d = real_memory.sample(num_from_D)
                    s_b.append(s); a_b.append(a); r_b.append(r); s_n_b.append(sn); d_b.append(d)

                # Sample from generated buffer Dg
                if num_from_Dg > 0 and len(Dg) >= num_from_Dg:
                    s, a, r, sn, d = Dg.sample(num_from_Dg)
                    s_b.append(s); a_b.append(a); r_b.append(r); s_n_b.append(sn); d_b.append(d)

                # Concatenate to form the final minibatch
                if len(s_b) > 0:
                    s_batch = np.concatenate(s_b, axis=0)
                    a_batch = np.concatenate(a_b, axis=0)
                    r_batch = np.concatenate(r_b, axis=0)
                    snext_batch = np.concatenate(s_n_b, axis=0)
                    d_batch = np.concatenate(d_b, axis=0)

                    # --- Perform DQN Update ---
                    states_t = torch.FloatTensor(s_batch).to(agent.device)
                    next_states_t = torch.FloatTensor(snext_batch).to(agent.device)
                    actions_t = torch.LongTensor(a_batch).unsqueeze(1).to(agent.device)
                    rewards_t = torch.FloatTensor(r_batch).unsqueeze(1).to(agent.device)
                    dones_t = torch.FloatTensor(d_batch).unsqueeze(1).to(agent.device)

                    # Double DQN logic
                    q_values = agent.policy_net(states_t).gather(1, actions_t)
                    with torch.no_grad():
                        next_actions = agent.policy_net(next_states_t).max(1)[1].unsqueeze(1)
                        next_q_values = agent.target_net(next_states_t).gather(1, next_actions)
                        expected_q_values = rewards_t + (agent.gamma * next_q_values * (1 - dones_t))
                    
                    loss = nn.SmoothL1Loss()(q_values, expected_q_values)
                    
                    agent.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(agent.policy_net.parameters(), 1.0)
                    agent.optimizer.step()

            if total_steps % TARGET_UPDATE_FREQ == 0: 
                agent.update_target_network()
        epsilon = EPSILON_END + (EPSILON_START - EPSILON_END) * \
               math.exp(-1. * total_steps / EPSILON_DECAY)
        
            
        
        temp_scores_window.append(episode_score)
        if episode % averaging_window == 0:
            avg_score = np.mean(temp_scores_window)
            averaged_scores.append(avg_score)
            temp_scores_window = []
            
            print(f"Exp: {exp_name} | Eps {episode-averaging_window+1}-{episode} | Avg Score: {avg_score:.2f} | Steps: {total_steps} | Epsilon: {epsilon:.4f}")
            plot_avg_rewards(averaged_scores, exp_name)
            # Live plotting (optional)
            if episode % plot_freq == 0 and len(averaged_scores) > 0:
                plt.figure(1); plt.clf()
                plt.title(f"Live Avg Scores for {exp_name} (Episode {episode})")
                plt.plot(averaged_scores); plt.grid(True)
                plt.xlabel(f"Episode Window (x{averaging_window})")
                plt.ylabel(f"Avg Score per {averaging_window} eps")
                plt.pause(0.1)

    env.close()
    return averaged_scores

# --- 6. Main Execution Block ---
if __name__ == '__main__':
    # --- Experiment Configuration ---
    EXPERIMENT_NAME = "Pong_Curiosity_VAE"
    NUM_RUNS = 3
    TOTAL_EPISODES = 2001
    AVERAGING_WINDOW = 10
    PLOT_FREQUENCY = 100
    
    # --- VAE World Model ---
    VAE_MODEL_PATH = "checkpoints_vae_improved/model_epoch_105.pth"

    # --- Agent and Training Hyperparameters ---
    STACK_SIZE = 4
    GAMMA = 0.99
    LEARNING_RATE = 1e-4
    EPSILON_START, EPSILON_END, EPSILON_DECAY = 1.0, 0.05, 100000
    BUFFER_SIZE = 20000  # Real experience buffer size
    TARGET_UPDATE_FREQ = 1000 # In episodes
    LEARNING_STARTS = 10000 # In total steps

    # --- Curiosity-Specific Hyperparameters ---
    BETA_INTRINSIC = 0.1       # Weight for the intrinsic reward
    DG_CAPACITY = 20000         # Capacity of the generated experience buffer
    MINIBATCH_M = 32            # Total size of the mixed minibatch for DQN training
    PROPORTION_G = 0.25     # Proportion of minibatch sampled from generated buffer Dg
    BATCH_SIZE_REAL = 64        # How many real experiences to sample for generating virtual ones

    # --- Run Experiment ---
    if not os.path.exists(VAE_MODEL_PATH):
        print(f"Error: VAE model file not found at {VAE_MODEL_PATH}.")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        world_model = WorldModel(VAE_MODEL_PATH, device)
        
        all_runs_scores = []
        safe_exp_name = sanitize_filename(EXPERIMENT_NAME)

        for i in range(NUM_RUNS):
            print(f"\n{'='*15} Starting Run {i + 1}/{NUM_RUNS} {'='*15}")
            scores_for_one_run = run_curiosity_pong_experiment(
                f"Run {i+1}", world_model, PLOT_FREQUENCY, AVERAGING_WINDOW
            )
            all_runs_scores.append(scores_for_one_run)
        
        print(f"\n{'='*15} All runs completed. Processing results... {'='*15}")
        min_len = min(len(scores) for scores in all_runs_scores)
        aligned_scores = np.array([scores[:min_len] for scores in all_runs_scores])
        mean_scores, std_scores = np.mean(aligned_scores, axis=0), np.std(aligned_scores, axis=0)
        
        output_dir, file_basename = save_experiment_results(mean_scores, std_scores, filename_prefix=safe_exp_name)
        
        episodes_axis = np.arange(min_len) * AVERAGING_WINDOW
        plt.figure(figsize=(12, 7))
        plt.plot(episodes_axis, mean_scores, label=f'Mean Score (over {NUM_RUNS} runs)', color='green')
        plt.fill_between(episodes_axis, mean_scores - std_scores, mean_scores + std_scores, 
                        color='green', alpha=0.2, label='±1 Std Dev')
        plt.title(f"Curiosity-Driven VAE DDQN Performance on Pong\n({EXPERIMENT_NAME})")
        plt.xlabel("Episode")
        plt.ylabel(f"Avg Score per {AVERAGING_WINDOW} Episodes")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plot_filename = f"{output_dir}/{file_basename}_plot.png"
        plt.savefig(plot_filename)
        print(f"✅ Final plot saved to {plot_filename}")
        plt.show()