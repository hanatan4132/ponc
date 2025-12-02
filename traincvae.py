import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import os
import torchvision.utils as vutils

# --- 模型定義和 Dataset (這部分與您提供的程式碼相同，無需修改) ---

# --- 1. ConditionalVAE 模型定義 (無需修改) ---
class ConditionalVAE(nn.Module):
    def __init__(self, latent_dim=32, action_dim=1, in_channels=2, out_channels=1):
        super(ConditionalVAE, self).__init__()
        # ... (您原始的模型程式碼，保持不變)
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.ReLU()
        )
        self.feature_map_size = 6
        self.flattened_size = 256 * self.feature_map_size * self.feature_map_size
        self.fc_mu = nn.Linear(self.flattened_size, latent_dim)
        self.fc_log_var = nn.Linear(self.flattened_size, latent_dim)
        self.decoder_fc = nn.Linear(latent_dim + action_dim, self.flattened_size)
        self.decoder_deconv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=0),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1, output_padding=0),
            nn.ReLU(),
            nn.ConvTranspose2d(32, out_channels, kernel_size=4, stride=2, padding=1, output_padding=0),
            nn.Sigmoid()
        )
        self.reward_predictor = nn.Sequential(
            nn.Linear(latent_dim + action_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def encode(self, x):
        h = self.encoder_conv(x)
        h = h.view(h.size(0), -1)
        mu = self.fc_mu(h)
        log_var = self.fc_log_var(h)
        return mu, log_var

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, action):
        z_action = torch.cat([z, action], dim=1)
        h_decoder = self.decoder_fc(z_action)
        h_decoder = h_decoder.view(h_decoder.size(0), 256, self.feature_map_size, self.feature_map_size)
        predicted_screen = self.decoder_deconv(h_decoder)
        predicted_screen = predicted_screen[:, :, 2:86, 2:86]
        predicted_reward = self.reward_predictor(z_action)
        return predicted_screen, predicted_reward

    def forward(self, screen_stack, action):
        mu, log_var = self.encode(screen_stack)
        z = self.reparameterize(mu, log_var)
        predicted_screen, predicted_reward = self.decode(z, action)
        return predicted_screen, predicted_reward, mu, log_var

# --- 2. GameDataset (無需修改) ---
class GameDataset(Dataset):
    def __init__(self, npz_path):
        # ... (您原始的 Dataset 程式碼，保持不變)
        data = np.load(npz_path)
        self.s_t = data['s_t']
        self.s_t_plus_1 = data['s_t_plus_1']
        self.s_t_plus_2 = data['s_t_plus_2']
        self.a_t = data['a_t']
        self.r_t_plus_1 = data['r_t_plus_1']
        print(f"Dataset loaded. Number of samples: {len(self.a_t)}")

    def __len__(self):
        return len(self.a_t)

    def process_frame(self, frame):
        if frame.ndim == 3 and frame.shape[2] == 1:
            frame = frame.squeeze(2)
        tensor = torch.from_numpy(frame).unsqueeze(0).float()
        return tensor

    def __getitem__(self, idx):
        s_t_proc = self.process_frame(self.s_t[idx])
        s_t_plus_1_proc = self.process_frame(self.s_t_plus_1[idx])
        input_stack = torch.cat([s_t_proc, s_t_plus_1_proc], dim=0)
        target_frame = self.process_frame(self.s_t_plus_2[idx])
        action = torch.tensor([self.a_t[idx]], dtype=torch.float32)
        reward = torch.tensor([self.r_t_plus_1[idx]], dtype=torch.float32)
        return input_stack, action, reward, target_frame


# --- 3. 損失函數 (無需修改) ---
def vae_loss_function(pred_screen, true_screen, pred_reward, true_reward, mu, log_var, beta):
    screen_loss = F.binary_cross_entropy(pred_screen, true_screen, reduction='sum')
    reward_loss = F.mse_loss(pred_reward, true_reward, reduction='sum')
    kld_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    total_loss = screen_loss + reward_loss + beta * kld_loss
    return total_loss, screen_loss, reward_loss, kld_loss

# --- 4. 可視化函式 (無需修改) ---
def save_reconstruction_comparison(model, device, vis_batch, epoch, save_dir):
    model.eval()
    with torch.no_grad():
        input_frames, action, _, target_frames = vis_batch
        input_frames, action = input_frames.to(device), action.to(device)
        pred_frames, _, _, _ = model(input_frames, action)
        target_frames, pred_frames = target_frames.cpu(), pred_frames.cpu()
        comparison_list = []
        for i in range(target_frames.size(0)):
            comparison_list.append(target_frames[i])
            comparison_list.append(pred_frames[i])
        comparison = torch.stack(comparison_list)
        save_path = os.path.join(save_dir, f"reconstruction_epoch_{epoch+1}.png")
        vutils.save_image(comparison, save_path, nrow=16)

# --- 5. 修改後的訓練函式 ---
# <<< MODIFIED: 增加 start_epoch 和 best_val_loss 參數 >>>
def train(model, train_loader, val_loader, optimizer, device, epochs, beta, 
          save_interval, model_save_dir, best_model_path, 
          vis_batch, vis_dir, start_epoch=0, best_val_loss=float('inf')):
    
    # <<< MODIFIED: best_val_loss 現在從外部傳入 >>>
    # best_val_loss = float('inf') 

    # <<< MODIFIED: 迴圈從 start_epoch 開始 >>>
    for epoch in range(start_epoch, epochs):
        kl_weight = beta * min((epoch + 1) / (epochs * 0.5), 1.0)

        model.train()
        train_loss_sum = 0
        for batch_idx, (input_frames, action, reward, target_frames) in enumerate(train_loader):
            # ... (內部訓練邏輯不變)
            input_frames, action, reward, target_frames = (d.to(device) for d in [input_frames, action, reward, target_frames])
            optimizer.zero_grad()
            pred_frames, pred_reward, mu, log_var = model(input_frames, action)
            loss, _, _, _ = vae_loss_function(pred_frames, target_frames, pred_reward, reward, mu, log_var, kl_weight)
            batch_loss = loss / len(input_frames)
            batch_loss.backward()
            optimizer.step()
            train_loss_sum += batch_loss.item()
        
        avg_train_loss = train_loss_sum / len(train_loader)

        model.eval()
        val_loss_sum = 0
        with torch.no_grad():
            for input_frames, action, reward, target_frames in val_loader:
                # ... (內部驗證邏輯不變)
                input_frames, action, reward, target_frames = (d.to(device) for d in [input_frames, action, reward, target_frames])
                pred_frames, pred_reward, mu, log_var = model(input_frames, action)
                loss, _, _, _ = vae_loss_function(pred_frames, target_frames, pred_reward, reward, mu, log_var, kl_weight)
                val_loss_sum += (loss / len(input_frames)).item()
        
        avg_val_loss = val_loss_sum / len(val_loader)
        
        print(f"Epoch [{epoch+1}/{epochs}] | KL Weight: {kl_weight:.4f} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        # --- <<< MODIFIED: 更新儲存邏輯，保存更完整的 checkpoint >>> ---
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            # 儲存包含 epoch 和 optimizer 狀態的字典
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_loss': best_val_loss,
            }, best_model_path)
            print(f"  -> New best model saved with Val Loss: {avg_val_loss:.4f}")

        if (epoch + 1) % save_interval == 0:
            periodic_path = os.path.join(model_save_dir, f"model_epoch_{epoch+1}.pth")
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_loss': best_val_loss,
            }, periodic_path)
            print(f"  -> Periodic checkpoint saved to {periodic_path}")

        save_reconstruction_comparison(model, device, vis_batch, epoch, vis_dir)
        print(f"  -> Reconstruction image saved for epoch {epoch+1}")
        print("-" * 50)

    print("Training finished.")


# --- 主執行區塊 ---
if __name__ == '__main__':
    # --- 超參數與路徑設定 (保持不變) ---
    DATA_PATH = "pong_dataset.npz"
    MODEL_SAVE_DIR = "checkpoints_vae"
    BEST_MODEL_PATH = os.path.join(MODEL_SAVE_DIR, "best_cvae_model.pth")
    VISUALIZATION_DIR = "visualizations_vae"
    
    LATENT_DIM = 128
    ACTION_DIM = 1
    LEARNING_RATE = 1e-4
    BATCH_SIZE = 64
    EPOCHS = 800
    BETA = 0.1
    SAVE_INTERVAL = 10
    VAL_SPLIT = 0.1

    RESUME_TRAINING = True 
    LOAD_MODEL_PATH = BEST_MODEL_PATH 

    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    os.makedirs(VISUALIZATION_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if not os.path.exists(DATA_PATH):
        print(f"錯誤: 在 '{DATA_PATH}' 找不到資料檔案。請先執行資料收集程式。")
    else:
        # 資料載入邏輯不變
        full_dataset = GameDataset(npz_path=DATA_PATH)
        val_size = int(len(full_dataset) * VAL_SPLIT)
        train_size = len(full_dataset) - val_size
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0)
        vis_batch = next(iter(val_loader))

        # 模型和優化器初始化
        model = ConditionalVAE(latent_dim=LATENT_DIM, in_channels=2, out_channels=1).to(device)
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

        start_epoch = 0
        best_val_loss = float('inf')

        # --- <<< MODIFIED: 使用 try-except 結構來兼容新舊模型檔案 >>> ---
        if RESUME_TRAINING and os.path.exists(LOAD_MODEL_PATH):
            print(f"Resuming training from checkpoint: {LOAD_MODEL_PATH}")
            checkpoint = torch.load(LOAD_MODEL_PATH, map_location=device)
            
            try:
                # 1. 嘗試用新的格式載入
                model.load_state_dict(checkpoint['model_state_dict'])
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                start_epoch = checkpoint['epoch']
                best_val_loss = checkpoint.get('best_val_loss', float('inf')) # .get()更安全
                print(f"Successfully loaded new format checkpoint.")
                print(f"Starting from epoch {start_epoch} with best validation loss {best_val_loss:.4f}")

            except (KeyError, TypeError):
                # 2. 如果失敗 (表示是舊格式)，則用舊的方式載入
                print("Could not find keys like 'model_state_dict'. Assuming old format...")
                model.load_state_dict(checkpoint)
                print("Successfully loaded old format model state_dict.")
                print("Optimizer state, epoch, and best_val_loss will start from scratch.")
                # 注意：舊格式無法恢復 optimizer, epoch 和 best_val_loss
                
        else:
            print("Starting training from scratch or checkpoint not found.")

        train(model, train_loader, val_loader, optimizer, device, EPOCHS, BETA,
              SAVE_INTERVAL, MODEL_SAVE_DIR, BEST_MODEL_PATH,
              vis_batch, VISUALIZATION_DIR,
              start_epoch=start_epoch, best_val_loss=best_val_loss)