import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import os
import torchvision.utils as vutils
from tqdm import tqdm # 引入 tqdm 以顯示進度條

# --- 1. CVAE 模型架構 (調整以匹配我們的需求) ---
# 您的模型架構包含 skip-connections，這很好。我們將其簡化並確保輸入輸出通道正確。
class ConditionalVAE_Lite(nn.Module):
    def __init__(self, latent_dim=256, num_actions=6, num_rewards=3, 
                 in_channels=4, out_channels=1):
        super(ConditionalVAE_Lite, self).__init__()
        self.latent_dim = latent_dim
        
        # --- Encoder (不變) ---
        self.enc_conv1 = nn.Sequential(nn.Conv2d(in_channels, 32, 4, 2, 1), nn.ReLU())
        self.enc_conv2 = nn.Sequential(nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU())
        self.enc_conv3 = nn.Sequential(nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU())
        self.enc_conv4 = nn.Sequential(nn.Conv2d(128, 256, 3, 2, 1), nn.ReLU())
        self.flattened_size = 256 * 6 * 6
        self.fc_mu = nn.Linear(self.flattened_size, latent_dim)
        self.fc_log_var = nn.Linear(self.flattened_size, latent_dim)

        # --- Decoder ---
        # 輸入維度現在是潛在向量 + one-hot動作 + one-hot獎勵
        self.decoder_fc = nn.Linear(latent_dim + num_actions + num_rewards, self.flattened_size)
        
        self.dec_deconv1 = nn.Sequential(nn.ConvTranspose2d(256, 128, 3, 2, 1, 1), nn.ReLU())
        self.dec_deconv2 = nn.Sequential(nn.ConvTranspose2d(128 + 128, 64, 3, 2, 1, 1), nn.ReLU())
        self.dec_deconv3 = nn.Sequential(nn.ConvTranspose2d(64 + 64, 32, 4, 2, 1), nn.ReLU())
        self.dec_deconv4 = nn.Sequential(nn.ConvTranspose2d(32 + 32, out_channels, 4, 2, 1), nn.Sigmoid())

    def encode(self, x):
        skip1 = self.enc_conv1(x)
        skip2 = self.enc_conv2(skip1)
        skip3 = self.enc_conv3(skip2)
        h_enc = self.enc_conv4(skip3)
        h_flat = h_enc.view(h_enc.size(0), -1)
        return self.fc_mu(h_flat), self.fc_log_var(h_flat), (skip1, skip2, skip3)

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, condition, skips):
        skip1, skip2, skip3 = skips
        
        # 將 z 和完整的 condition (action + reward) 拼接
        z_condition = torch.cat([z, condition], dim=1)
        
        h_dec = self.decoder_fc(z_condition).view(z.size(0), 256, 6, 6)
        
        h_dec = self.dec_deconv1(h_dec)
        h_dec = F.interpolate(h_dec, size=skip3.shape[2:], mode='bilinear', align_corners=False)
        h_dec = torch.cat([h_dec, skip3], dim=1)
        
        h_dec = self.dec_deconv2(h_dec)
        h_dec = F.interpolate(h_dec, size=skip2.shape[2:], mode='bilinear', align_corners=False)
        h_dec = torch.cat([h_dec, skip2], dim=1)
        
        h_dec = self.dec_deconv3(h_dec)
        h_dec = F.interpolate(h_dec, size=skip1.shape[2:], mode='bilinear', align_corners=False)
        h_dec = torch.cat([h_dec, skip1], dim=1)
        
        predicted_screen = self.dec_deconv4(h_dec)
        return predicted_screen

    def forward(self, input_future_states, action_one_hot, reward_one_hot):
        mu, log_var, skips = self.encode(input_future_states)
        z = self.reparameterize(mu, log_var)
        
        # 將 action 和 reward 的 one-hot 向量拼接成一個完整的 condition
        condition = torch.cat([action_one_hot, reward_one_hot], dim=1)
        
        predicted_past_state = self.decode(z, condition, skips)
        return predicted_past_state, mu, log_var

# --- 2. MODIFIED: 適配扁平化資料集的 Dataset ---
class GameTransitionDataset(Dataset):
    def __init__(self, npz_path, num_actions=6, num_rewards=3):
        print(f"Loading dataset from: {npz_path}")
        data = np.load(npz_path)
        self.target_states = data['states']
        self.actions = data['actions']
        self.rewards = data['rewards'] # 獎勵值是 -10, 0, 10
        self.input_states = data['next_states']
        
        self.num_actions = num_actions
        self.num_rewards = num_rewards
        
        # 創建一個獎勵到索引的映射
        # 我們假設獎勵的值是 -10, 0, 10
        self.reward_map = {-1.0: 0, 0.0: 1, 1.0: 2}
        
        print(f"Dataset loaded. Number of transitions: {len(self.actions)}")

    def __len__(self):
        return len(self.actions)

    def __getitem__(self, idx):
        input_st = torch.from_numpy(self.input_states[idx]).float()/255
        target_st = torch.from_numpy(self.target_states[idx]).float().unsqueeze(0)/255
        
        # --- 核心修正 ---
        # 動作
        action_idx = self.actions[idx]
        # 在創建 tensor 時明確指定 dtype=torch.long
        action_tensor = torch.tensor(action_idx, dtype=torch.long)
        action_one_hot = F.one_hot(action_tensor, num_classes=self.num_actions).float()
        
        # 獎勵
        reward_val = self.rewards[idx]
        reward_idx = self.reward_map.get(reward_val, 1) # 如果遇到未知獎勵，默認為 0 (索引1)
        # 同樣，明確指定 dtype=torch.long
        reward_tensor = torch.tensor(reward_idx, dtype=torch.long)
        reward_one_hot = F.one_hot(reward_tensor, num_classes=self.num_rewards).float()

        return input_st, action_one_hot, reward_one_hot, target_st


# --- 3. 損失函數 (微調 reward_loss 的目標形狀) ---
def vae_loss_function(pred_screen, true_screen, mu, log_var, beta, loss_type='mse'):
    if loss_type.lower() == 'mse':
        screen_loss = F.mse_loss(pred_screen, true_screen, reduction='sum')
    else:
        screen_loss = F.binary_cross_entropy(pred_screen, true_screen, reduction='sum')
    
    kld_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    
    total_loss = screen_loss + (beta * kld_loss)
    return total_loss, screen_loss, kld_loss
# --- 4. MODIFIED: 簡化的可視化函式 ---
def save_reconstruction_comparison(model, device, vis_batch, epoch, save_dir):
    model.eval()
    with torch.no_grad():
        input_states, actions_oh, rewards_oh, target_states = vis_batch
        input_states, actions_oh, rewards_oh = input_states.to(device), actions_oh.to(device), rewards_oh.to(device)
        pred_states, _, _ = model(input_states, actions_oh, rewards_oh)
        
        # (繪圖邏輯不變)
        input_last_frame = input_states[:, -1:, :, :].cpu()
        comparison = torch.cat([input_last_frame, target_states.cpu(), pred_states.cpu()])
    save_path = os.path.join(save_dir, f"reconstruction_epoch_{epoch+1}.png")
    vutils.save_image(comparison, save_path, nrow=len(input_states))

# --- 5. MODIFIED: 簡化的訓練函式 ---
def train(model, train_loader, val_loader, optimizer, device, epochs, beta, loss_type,
          save_interval, model_save_dir, best_model_path,
          vis_batch, vis_dir, start_epoch, best_val_loss=float('inf')):

    for epoch in range(start_epoch, epochs):
        model.train()
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch in progress_bar:
            input_states, actions_oh, rewards_oh, target_states = [d.to(device) for d in batch]
            #print(target_states[0])
            optimizer.zero_grad()
            pred_states, mu, log_var = model(input_states, actions_oh, rewards_oh)
            loss, _, _ = vae_loss_function(
                pred_states, target_states, mu, log_var, beta, loss_type
            )
            loss.backward()
            optimizer.step()
            progress_bar.set_postfix({'Loss': f"{loss.item()/len(input_states):.2f}"})

        # --- 驗證迴圈 ---
        model.eval()
        val_loss_sum = 0
        with torch.no_grad():
            for batch in val_loader:
                input_states, actions_oh, rewards_oh, target_states = [d.to(device) for d in batch]
                pred_states, mu, log_var = model(input_states, actions_oh, rewards_oh)
                loss, _, _ = vae_loss_function(pred_states, target_states, mu, log_var, beta, loss_type)
                val_loss_sum += loss.item()

        avg_val_loss = val_loss_sum / len(val_loader.dataset)
        print(f"Epoch [{epoch+1}/{epochs}] | Avg Val Loss: {avg_val_loss:.4f}")
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({'epoch': epoch + 1, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'best_val_loss': best_val_loss}, best_model_path)
            print(f"  -> New best model saved.")

        if (epoch + 1) % save_interval == 0:
            save_reconstruction_comparison(model, device, vis_batch, epoch, vis_dir)
            periodic_path = os.path.join(model_save_dir, f"model_epoch_{avg_val_loss}.pth")
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_loss': best_val_loss,
            }, periodic_path)
# --- 主執行區塊 ---
if __name__ == '__main__':
    DATA_PATH = "pong_sliced_dataset.npz" # <<< 使用我們最新的資料集
    MODEL_SAVE_DIR = "checkpoints_cvae_reverse"
    VISUALIZATION_DIR = "visualizations_cvae_reverse"
    BEST_MODEL_PATH = os.path.join(MODEL_SAVE_DIR, "best_model.pth")
    NUM_ACTIONS = 6 # Pong 環境有 6 個原始動作

    NUM_REWARDS = 3 
    LOSS_TYPE = 'mse'      
    LATENT_DIM = 256
    ACTION_DIM = 1
    LEARNING_RATE = 0.0002
    BATCH_SIZE = 64
    EPOCHS = 500
    BETA = 0.8
    REWARD_WEIGHT = 1 # 給予獎勵損失更高的權重
    SAVE_INTERVAL = 10
    VAL_SPLIT = 0.1
    RESUME_TRAINING = False

    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    os.makedirs(VISUALIZATION_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"在 '{DATA_PATH}' 找不到資料檔案。")

    full_dataset = GameTransitionDataset(npz_path=DATA_PATH, num_actions=NUM_ACTIONS, num_rewards=NUM_REWARDS)
    val_size = int(len(full_dataset) * VAL_SPLIT)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    
    vis_batch = next(iter(val_loader))

    model = ConditionalVAE_Lite(
        latent_dim=LATENT_DIM,
        num_actions=NUM_ACTIONS,
        num_rewards=NUM_REWARDS,
        in_channels=4, 
        out_channels=1
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    start_epoch = 0
    best_val_loss = float('inf')
    if RESUME_TRAINING and os.path.exists(BEST_MODEL_PATH):
        print(f"Resuming training from checkpoint: {BEST_MODEL_PATH}")
        checkpoint = torch.load(BEST_MODEL_PATH, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        best_val_loss = checkpoint.get('best_val_loss', float('inf'))
    else:
        print("Starting training from scratch.")

    train(model, train_loader, val_loader, optimizer, device, EPOCHS, BETA, LOSS_TYPE,
          SAVE_INTERVAL, MODEL_SAVE_DIR, BEST_MODEL_PATH,
          vis_batch, VISUALIZATION_DIR, start_epoch=start_epoch, best_val_loss=best_val_loss)