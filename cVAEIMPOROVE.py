import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import os
import torchvision.utils as vutils

# --- 1. CVAE 模型架構 (微調通道數) ---
# 你的模型架構很好，我們只需要調整輸入和輸出的通道數以匹配 FrameStack
class ConditionalVAE_Lite(nn.Module):
    def __init__(self, latent_dim=256, action_dim=1, in_channels=4, out_channels=4): # MODIFIED: in_channels/out_channels from 2 -> 4
        super(ConditionalVAE_Lite, self).__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim

        # --- Encoder ---
        self.enc_conv1 = nn.Sequential(nn.Conv2d(in_channels, 32, 4, 2, 1), nn.ReLU())
        self.enc_conv2 = nn.Sequential(nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU())
        self.enc_conv3 = nn.Sequential(nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU())
        self.enc_conv4 = nn.Sequential(nn.Conv2d(128, 256, 3, 2, 1), nn.ReLU())
        
        self.flattened_size = 256 * 6 * 6
        self.fc_mu = nn.Linear(self.flattened_size, latent_dim)
        self.fc_log_var = nn.Linear(self.flattened_size, latent_dim)

        # --- Decoder ---
        self.decoder_fc = nn.Linear(latent_dim + action_dim, self.flattened_size)
        
        self.dec_deconv1 = nn.Sequential(nn.ConvTranspose2d(256, 128, 3, 2, 1, 1), nn.ReLU())
        self.dec_deconv2 = nn.Sequential(nn.ConvTranspose2d(128 + 128, 64, 3, 2, 1, 0), nn.ReLU())
        self.dec_deconv3 = nn.Sequential(nn.ConvTranspose2d(64 + 64, 32, 4, 2, 1), nn.ReLU())
        self.dec_deconv4 = nn.Sequential(nn.ConvTranspose2d(32 + 32, out_channels, 4, 2, 1), nn.Sigmoid()) # MODIFIED: out_channels

        # --- Reward Predictor ---
        self.reward_predictor = nn.Sequential(
            nn.Linear(latent_dim + action_dim, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 1)
        )

    def encode(self, x):
        skip1 = self.enc_conv1(x)
        skip2 = self.enc_conv2(skip1)
        skip3 = self.enc_conv3(skip2)
        skip4 = self.enc_conv4(skip3)
        h = skip4.view(skip4.size(0), -1)
        return self.fc_mu(h), self.fc_log_var(h), (skip1, skip2, skip3)

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, action, skips):
        skip1, skip2, skip3 = skips
        z_action = torch.cat([z, action], dim=1)
        h = self.decoder_fc(z_action).view(z.size(0), 256, 6, 6)
        
        h = self.dec_deconv1(h)[:, :, :11, :11]
        h = torch.cat([h, skip3], dim=1)
        h = self.dec_deconv2(h)
        h = torch.cat([h, skip2], dim=1)
        h = self.dec_deconv3(h)
        h = torch.cat([h, skip1], dim=1)
        
        predicted_screen = self.dec_deconv4(h)
        predicted_reward = self.reward_predictor(z_action)
        return predicted_screen, predicted_reward

    def forward(self, state, action):
        mu, log_var, skips = self.encode(state)
        z = self.reparameterize(mu, log_var)
        predicted_state, predicted_reward = self.decode(z, action, skips)
        return predicted_state, predicted_reward, mu, log_var

# --- 2. NEW SequentialGameDataset ---
class SequentialGameDataset(Dataset):
    def __init__(self, npz_path):
        data = np.load(npz_path)
        # 載入新的資料鍵
        self.states = data['states']
        self.actions = data['actions']
        self.rewards = data['rewards']
        
        print(f"Sequential dataset loaded. Number of sequences: {len(self.actions)}")
        print(f"States shape per item: {self.states.shape[1:]}")
        print(f"Actions shape per item: {self.actions.shape[1:]}")
        
        # --- 核心改動 1: 定義動作映射字典 ---
        # 原始動作 -> 新動作
        # {0:NOOP, 1:FIRE, 2:UP, 3:DOWN, 4:UPFIRE, 5:DOWNFIRE} -> {0:STAY, 1:UP, 2:DOWN}
        self.action_map = {
            0: 0,  # NOOP -> STAY
            1: 0,  # FIRE -> STAY
            2: 1,  # RIGHT (UP) -> UP
            4: 1,  # RIGHTFIRE (UPFIRE) -> UP
            3: 2,  # LEFT (DOWN) -> DOWN
            5: 2   # LEFTFIRE (DOWNFIRE) -> DOWN
        }
        print(f"Action mapping enabled: {self.action_map}")

    def __len__(self):
        return len(self.actions)

    def __getitem__(self, idx):
        # 狀態是 uint8 [0, 255]，轉換為 float [0, 1]
        # 注意：我們假設您的 CVAE 模型期望輸入是 [0,1] 的 float
        states_seq_np = self.states[idx].astype(np.float32) 
        states_seq = torch.from_numpy(states_seq_np)
        
        # s_t 是序列的第一個狀態
        start_state = states_seq[0]
        # target_states 是序列中後續的狀態
        target_states = states_seq[1:]

        # --- 核心改動 2: 應用動作映射 ---
        original_actions_seq = self.actions[idx] # 獲取原始動作序列, e.g., [1, 2, 5, 0]
        
        # 使用 list comprehension 和字典的 .get() 方法進行安全映射
        # 如果遇到不在字典中的鍵，默認為 0 (STAY)
        mapped_actions_seq = [self.action_map.get(action, 0) for action in original_actions_seq]
        
        # 將映射後的動作序列轉換為 Tensor
        # 根據您的模型需求，可能需要 float() 或 long()
        # 如果您的模型使用 Action Embedding，則需要 long()
        # 如果您的模型使用 One-Hot，也需要 long() 來創建 one-hot
        action_seq = torch.tensor(mapped_actions_seq, dtype=torch.long) 
        
        reward_seq = torch.from_numpy(self.rewards[idx]).float()

        return start_state, action_seq, reward_seq, target_states

# --- 3. 損失函數 (無需修改) ---
def vae_loss_function(pred_screen, true_screen, pred_reward, true_reward, mu, log_var, beta, loss_type='mse'):
    if loss_type.lower() == 'mse':
        screen_loss = F.mse_loss(pred_screen, true_screen, reduction='sum')
    else: # BCE
        screen_loss = F.binary_cross_entropy(pred_screen, true_screen, reduction='sum')
    
    reward_loss = F.mse_loss(pred_reward, true_reward, reduction='sum')
    kld_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    
    total_loss = screen_loss + reward_loss + beta * kld_loss
    return total_loss, screen_loss, reward_loss, kld_loss

# --- 4. 可視化函式 (修改以處理序列) ---
def save_reconstruction_comparison(model, device, vis_batch, epoch, save_dir, sequence_length):
    model.eval()
    with torch.no_grad():
        start_state, action_seq, _, target_states_seq = vis_batch
        start_state = start_state.to(device)
        action_seq = action_seq.to(device)

        current_state = start_state
        
        comparison_list = []
        for t in range(sequence_length):
            action_t = action_seq[:, t:t+1] # Shape: (batch, 1)
            
            # 預測下一幀
            pred_state, _, _, _ = model(current_state, action_t)
            
            # 準備可視化
            true_target_state = target_states_seq[:, t, :, :, :].cpu()
            
            # 只取每個 state stack 的最後一張 frame 來比較，視覺上更清晰
            current_state_last_frame = current_state[:, -1:, :, :].cpu()
            true_target_last_frame = true_target_state[:, -1:, :, :].cpu()
            pred_state_last_frame = pred_state[:, -1:, :, :].cpu()

            for i in range(pred_state.size(0)):
                comparison_list.append(current_state_last_frame[i])
                comparison_list.append(true_target_last_frame[i])
                comparison_list.append(pred_state_last_frame[i])
            
            # Teacher Forcing: 下一步的輸入使用真實的目標狀態
            current_state = target_states_seq[:, t, :, :, :].to(device)
            
    comparison = torch.stack(comparison_list)
    save_path = os.path.join(save_dir, f"reconstruction_epoch_{epoch+1}.png")
    # 每 3 張為一組 (輸入, 真實, 預測)
    vutils.save_image(comparison, save_path, nrow=3 * 4) # 每行顯示4組比較

# --- 5. NEW 訓練函式 (採用序列預測和 Teacher Forcing) ---
def train(model, train_loader, val_loader, optimizer, device, epochs, beta, loss_type,
          save_interval, model_save_dir, best_model_path, 
          vis_batch, vis_dir, sequence_length,
          start_epoch=0, best_val_loss=float('inf')):
    
    for epoch in range(start_epoch, epochs):
        model.train()
        train_loss_sum, train_screen_loss_sum, train_kld_loss_sum = 0, 0, 0

        for batch_idx, (start_state, action_seq, reward_seq, target_states_seq) in enumerate(train_loader):
            start_state, action_seq, reward_seq, target_states_seq = (
                d.to(device) for d in [start_state, action_seq, reward_seq, target_states_seq]
            )
            
            optimizer.zero_grad()
            
            # --- 序列預測迴圈 ---
            total_loss, total_screen_loss, total_kld_loss = 0, 0, 0
            current_state = start_state

            for t in range(sequence_length):
                action_t = action_seq[:, t:t+1]         # 當前動作 (Batch, 1)
                target_state_t = target_states_seq[:, t] # 當前目標狀態 (Batch, 4, 84, 84)
                target_reward_t = reward_seq[:, t:t+1]   # 當前目標獎勵 (Batch, 1)

                # 模型前向傳播
                pred_state, pred_reward, mu, log_var = model(current_state, action_t)
                
                # 計算單步損失
                loss, screen_loss, _, kld_loss = vae_loss_function(
                    pred_state, target_state_t, pred_reward, target_reward_t, mu, log_var, beta, loss_type
                )
                
                # 累加序列損失
                total_loss += loss
                total_screen_loss += screen_loss
                total_kld_loss += kld_loss
                
                # Teacher Forcing: 下一步的輸入使用真實的目標狀態
                current_state = target_state_t

            # --- 迴圈結束 ---

            # 對整個序列的平均損失進行反向傳播
            batch_loss = total_loss / (len(start_state) * sequence_length)
            batch_loss.backward()
            optimizer.step()
            
            train_loss_sum += batch_loss.item()
            train_screen_loss_sum += (total_screen_loss / (len(start_state) * sequence_length)).item()
            train_kld_loss_sum += (total_kld_loss / (len(start_state) * sequence_length)).item()

        avg_train_loss = train_loss_sum / len(train_loader)
        avg_screen_loss = train_screen_loss_sum / len(train_loader)
        avg_kld_loss = train_kld_loss_sum / len(train_loader)

        # --- 驗證迴圈 (同樣採用序列預測) ---
        model.eval()
        val_loss_sum = 0
        with torch.no_grad():
            for start_state, action_seq, reward_seq, target_states_seq in val_loader:
                start_state, action_seq, reward_seq, target_states_seq = (
                    d.to(device) for d in [start_state, action_seq, reward_seq, target_states_seq]
                )
                
                total_val_loss = 0
                current_state = start_state
                for t in range(sequence_length):
                    action_t = action_seq[:, t:t+1]
                    target_state_t = target_states_seq[:, t]
                    target_reward_t = reward_seq[:, t:t+1]

                    pred_state, pred_reward, mu, log_var = model(current_state, action_t)
                    loss, _, _, _ = vae_loss_function(
                        pred_state, target_state_t, pred_reward, target_reward_t, mu, log_var, beta, loss_type
                    )
                    total_val_loss += loss
                    current_state = target_state_t
                
                val_loss_sum += (total_val_loss / (len(start_state) * sequence_length)).item()
        
        avg_val_loss = val_loss_sum / len(val_loader)
        
        print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {avg_train_loss:.2f} (Screen: {avg_screen_loss:.2f}, KLD: {avg_kld_loss:.2f}) | Val Loss: {avg_val_loss:.2f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'epoch': epoch + 1, 'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(), 'best_val_loss': best_val_loss,
            }, best_model_path)
            print(f"  -> New best model saved with Val Loss: {avg_val_loss:.4f}")

        if (epoch + 1) % save_interval == 0:
            save_reconstruction_comparison(model, device, vis_batch, epoch, vis_dir, sequence_length)

# --- 主執行區塊 ---
if __name__ == '__main__':
    # --- 超參數與路徑設定 ---
    DATA_PATH = "pong_dataset_sequential.npz" # MODIFIED: 使用新的資料集
    MODEL_SAVE_DIR = "checkpoints_vae_sequential"
    VISUALIZATION_DIR = "visualizations_vae_sequential"
    
    LOSS_TYPE = 'mse'      
    SEQUENCE_LENGTH = 3   # 我們設定的序列長度

    LATENT_DIM = 256
    ACTION_DIM = 1
    LEARNING_RATE = 0.0002
    BATCH_SIZE = 64       # 因為序列處理更耗記憶體，可以適當減小 BATCH_SIZE
    EPOCHS = 500
    BETA = 0.8            # 使用 MSE 時，BETA=1.0 通常是一個好的起點
    SAVE_INTERVAL = 10
    VAL_SPLIT = 0.1

    RESUME_TRAINING = False
    BEST_MODEL_PATH = os.path.join(MODEL_SAVE_DIR, "best_sequential023.pth")
    LOAD_MODEL_PATH = BEST_MODEL_PATH 

    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    os.makedirs(VISUALIZATION_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- Configuration ---")
    print(f"Device: {device}, Loss Type: {LOSS_TYPE}, Sequence Length: {SEQUENCE_LENGTH}")
    print(f"Latent Dim: {LATENT_DIM}, Beta: {BETA}, Batch Size: {BATCH_SIZE}")
    print(f"---------------------")

    if not os.path.exists(DATA_PATH):
        print(f"錯誤: 在 '{DATA_PATH}' 找不到資料檔案。請先運行資料收集腳本。")
    else:
        full_dataset = SequentialGameDataset(npz_path=DATA_PATH) # MODIFIED
        val_size = int(len(full_dataset) * VAL_SPLIT)
        train_size = len(full_dataset) - val_size
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
        
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0, pin_memory=True)
        
        # 取得一個批次用於可視化
        vis_batch = next(iter(val_loader))

        # MODIFIED: 初始化模型時傳入正確的通道數
        model = ConditionalVAE_Lite(latent_dim=LATENT_DIM, in_channels=4, out_channels=4).to(device)
        
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

        start_epoch = 0
        best_val_loss = float('inf')

        if RESUME_TRAINING and os.path.exists(LOAD_MODEL_PATH):
            print(f"Resuming training from checkpoint: {LOAD_MODEL_PATH}")
            checkpoint = torch.load(LOAD_MODEL_PATH, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch']
            best_val_loss = checkpoint.get('best_val_loss', float('inf'))
            print(f"Resumed from epoch {start_epoch} with best validation loss {best_val_loss:.4f}")
        else:
            print("Starting training from scratch.")

        train(model, train_loader, val_loader, optimizer, device, EPOCHS, BETA, LOSS_TYPE,
              SAVE_INTERVAL, MODEL_SAVE_DIR, BEST_MODEL_PATH,
              vis_batch, VISUALIZATION_DIR, sequence_length=SEQUENCE_LENGTH,
              start_epoch=start_epoch, best_val_loss=best_val_loss)