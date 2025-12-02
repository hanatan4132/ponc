import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import os
import torchvision.utils as vutils

# --- 1. Reverse CVAE 模型架構 ---
class ReverseConditionalVAE(nn.Module):
    def __init__(self, latent_dim=256, action_dim=1, in_channels=4, out_channels=4):
        super(ReverseConditionalVAE, self).__init__()
        self.latent_dim = latent_dim
        
        # Encoder
        self.enc_conv1 = nn.Sequential(nn.Conv2d(in_channels, 32, 4, 2, 1), nn.ReLU())
        self.enc_conv2 = nn.Sequential(nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU())
        self.enc_conv3 = nn.Sequential(nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU())
        self.enc_conv4 = nn.Sequential(nn.Conv2d(128, 256, 3, 2, 1), nn.ReLU())
        
        self.flattened_size = 256 * 6 * 6
        self.fc_mu = nn.Linear(self.flattened_size, latent_dim)
        self.fc_log_var = nn.Linear(self.flattened_size, latent_dim)

        # Decoder
        # 輸入 latent z + action (condition)
        self.decoder_fc = nn.Linear(latent_dim + action_dim, self.flattened_size)
        
        self.dec_deconv1 = nn.Sequential(nn.ConvTranspose2d(256, 128, 3, 2, 1, 1), nn.ReLU())
        self.dec_deconv2 = nn.Sequential(nn.ConvTranspose2d(128 + 128, 64, 3, 2, 1, 0), nn.ReLU())
        self.dec_deconv3 = nn.Sequential(nn.ConvTranspose2d(64 + 64, 32, 4, 2, 1), nn.ReLU())
        # 最後一層輸出預測的 "過去狀態"
        self.dec_deconv4 = nn.Sequential(nn.ConvTranspose2d(32 + 32, out_channels, 4, 2, 1), nn.Sigmoid()) 

        # Reverse Reward Predictor (預測該動作產生的獎勵)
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
        
        # 將 Action 與 Latent Vector 串接
        z_action = torch.cat([z, action], dim=1)
        
        h = self.decoder_fc(z_action).view(z.size(0), 256, 6, 6)
        
        h = self.dec_deconv1(h)[:, :, :11, :11]
        h = torch.cat([h, skip3], dim=1)
        h = self.dec_deconv2(h)
        h = torch.cat([h, skip2], dim=1)
        h = self.dec_deconv3(h)
        h = torch.cat([h, skip1], dim=1)
        
        predicted_prev_screen = self.dec_deconv4(h)
        predicted_reward = self.reward_predictor(z_action)
        return predicted_prev_screen, predicted_reward

    def forward(self, next_state, action):
        mu, log_var, skips = self.encode(next_state)
        z = self.reparameterize(mu, log_var)
        predicted_prev_state, predicted_reward = self.decode(z, action, skips)
        return predicted_prev_state, predicted_reward, mu, log_var

# --- 2. Reverse Sequence Dataset (History Reconstruction Version) ---
class ReverseSequentialDataset(Dataset):
    def __init__(self, npz_path):
        if not os.path.exists(npz_path):
             raise FileNotFoundError(f"Dataset not found at {npz_path}")
             
        data = np.load(npz_path)
        self.states = data['states']
        self.actions = data['actions']
        self.rewards = data['rewards']
        
        print(f"Reverse dataset loaded.")
        print(f"Total sequences: {len(self.actions)}")
        print(f"Action shape per step: {self.actions.shape[-1]} (Should be 4)")
        
        # 動作映射字典 (將 Pong 的 0-5 映射到 0,1,2)
        

    def __len__(self):
        return len(self.actions)

    def __getitem__(self, idx):
        # 取得 raw data
        raw_states = self.states[idx].astype(np.float32)
        
        # --- [關鍵修改]: History Reconstruction ---
        # 我們的 Buffer 是 [a_t-3, a_t-2, a_t-1, a_t]
        # 我們要取出 index 0 (即 a_t-3)
        # 這是造成該時刻 "最舊一幀" 出現的原始動作
        current_actions_raw = self.actions[idx][:, 0] 
        
        # 獎勵簡單取最後一個即可
        current_rewards = self.rewards[idx][:, -1]

        # --- 倒轉序列 (未來 -> 過去) ---
        reversed_states = raw_states[::-1].copy()
        reversed_actions = current_actions_raw[::-1].copy()
        reversed_rewards = current_rewards[::-1].copy()

        states_seq = torch.from_numpy(reversed_states)
        
        
        action_seq = torch.tensor(reversed_actions, dtype=torch.float32) # 轉為 float 供 concat 使用
        
        reward_seq = torch.from_numpy(reversed_rewards).float()

        return states_seq, action_seq, reward_seq

# --- 3. 損失函數 (含 Channel Weighting) ---
def vae_loss_function(pred_screen, true_screen, pred_reward, true_reward, mu, log_var, beta):
    # true_screen shape: [Batch, 4, 84, 84]
    
    # --- [關鍵修改]: 加權 Loss ---
    # Channel 0 是 "最舊的一幀" (Oldest Frame)
    # 這是從輸入 (Next State) 中完全消失的部分，必須靠動作反推出來。
    # 我們給予這部分極高的權重，強迫模型學習 "History Reconstruction"。
    
    # 1. Oldest Frame Loss (Weight = 10.0)
    recon_oldest = pred_screen[:, 0, :, :]
    true_oldest = true_screen[:, 0, :, :]
    loss_oldest = F.mse_loss(recon_oldest, true_oldest, reduction='sum')
    
    # 2. Recent Frames Loss (Weight = 1.0)
    # 這部分只需要模型學會把輸入的 Channel 0,1,2 搬移到 輸出的 1,2,3
    recon_recent = pred_screen[:, 1:, :, :]
    true_recent = true_screen[:, 1:, :, :]
    loss_recent = F.mse_loss(recon_recent, true_recent, reduction='sum')
    
    # 總合成像 Loss
    screen_loss = (loss_oldest) + loss_recent
    
    # 3. 其他 Loss
    reward_loss = F.mse_loss(pred_reward, true_reward, reduction='sum')
    kld_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    
    total_loss = screen_loss + reward_loss + beta * kld_loss
    
    return total_loss, screen_loss, reward_loss, kld_loss

# --- 4. 可視化函式 ---
def save_reverse_reconstruction(model, device, vis_batch, epoch, save_dir, sequence_length):
    model.eval()
    with torch.no_grad():
        states_seq, action_seq, _, = vis_batch
        states_seq = states_seq.to(device)
        action_seq = action_seq.to(device)

        comparison_list = []
        num_samples = min(states_seq.size(0), 5) # 畫 5 組樣本
        
        for i in range(num_samples):
            # 取序列中的第一對 (最新 -> 次新) 來畫圖
            t = 0 
            next_state = states_seq[i, t].unsqueeze(0)
            curr_action = action_seq[i, t].view(1, 1)
            true_prev_state = states_seq[i, t+1].unsqueeze(0)
            
            pred_prev_state, _, _, _ = model(next_state, curr_action)
            
            # 視覺化: 我們特別把 Channel 0 (最難還原的那一幀) 拿出來看
            # Row 1: 輸入 (Next State) 的 Channel 0 (其實是時間軸上的 t-2)
            # Row 2: 目標 (Prev State) 的 Channel 0 (時間軸上的 t-3, 被反推的目標)
            # Row 3: 預測 (Pred State) 的 Channel 0
            
            img_input_ref = next_state[:, 0:1, :, :].cpu() # 參考用
            img_target = true_prev_state[:, 0:1, :, :].cpu()
            img_pred = pred_prev_state[:, 0:1, :, :].cpu()
            
            comparison_list.extend([img_input_ref[0], img_target[0], img_pred[0]])

    comparison = torch.stack(comparison_list)
    save_path = os.path.join(save_dir, f"reverse_recon_epoch_{epoch+1}.png")
    # nrow=3 表示每一列顯示: [Input Ref] [Target Oldest] [Pred Oldest]
    vutils.save_image(comparison, save_path, nrow=3) 

# --- 5. 訓練迴圈 ---
def train_reverse(model, train_loader, val_loader, optimizer, device, epochs, beta,
                  save_interval, model_save_dir, best_model_path, 
                  vis_batch, vis_dir, sequence_length=3):
    
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        model.train()
        train_loss_sum, train_screen_loss_sum, train_kld_loss_sum = 0, 0, 0

        for batch_idx, (states_seq, action_seq, reward_seq) in enumerate(train_loader):
            states_seq = states_seq.to(device)
            action_seq = action_seq.to(device) # float tensor
            reward_seq = reward_seq.to(device)
            
            optimizer.zero_grad()
            
            total_loss = 0
            total_screen_loss = 0
            total_kld_loss = 0
            
            # 序列長度迭代
            for t in range(sequence_length):
                # Reverse Logic:
                # states_seq 是 [Future ... Past]
                # t 是 Future (Input), t+1 是 Past (Target)
                
                input_next_state = states_seq[:, t]
                target_prev_state = states_seq[:, t+1]
                
                input_action = action_seq[:, t].view(-1, 1)
                target_reward = reward_seq[:, t].view(-1, 1)
                
                # Forward
                pred_prev_state, pred_reward, mu, log_var = model(input_next_state, input_action)
                
                loss, screen_loss, _, kld_loss = vae_loss_function(
                    pred_prev_state, target_prev_state, pred_reward, target_reward, mu, log_var, beta
                )
                
                total_loss += loss
                total_screen_loss += screen_loss
                total_kld_loss += kld_loss
            
            # Backprop (Average over sequence)
            batch_loss = total_loss / (len(states_seq) * sequence_length)
            batch_loss.backward()
            optimizer.step()
            
            train_loss_sum += batch_loss.item()
            train_screen_loss_sum += (total_screen_loss / (len(states_seq) * sequence_length)).item()
            train_kld_loss_sum += (total_kld_loss / (len(states_seq) * sequence_length)).item()

        avg_train_loss = train_loss_sum / len(train_loader)
        avg_screen_loss = train_screen_loss_sum / len(train_loader)
        avg_kld_loss = train_kld_loss_sum / len(train_loader) # 新增: 平均 KL Loss
        
        # Validation
        model.eval()
        val_loss_sum = 0
        with torch.no_grad():
            for states_seq, action_seq, reward_seq in val_loader:
                states_seq = states_seq.to(device)
                action_seq = action_seq.to(device)
                reward_seq = reward_seq.to(device)
                
                seq_val_loss = 0
                for t in range(sequence_length):
                    input_next_state = states_seq[:, t]
                    target_prev_state = states_seq[:, t+1]
                    input_action = action_seq[:, t].view(-1, 1)
                    target_reward = reward_seq[:, t].view(-1, 1)

                    pred_prev_state, pred_reward, mu, log_var = model(input_next_state, input_action)
                    loss, _, _, _ = vae_loss_function(
                        pred_prev_state, target_prev_state, pred_reward, target_reward, mu, log_var, beta
                    )
                    seq_val_loss += loss
                
                val_loss_sum += (seq_val_loss / (len(states_seq) * sequence_length)).item()
        
        avg_val_loss = val_loss_sum / len(val_loader)
        
        # --- [修改] 顯示 KLD Loss ---
        print(f"Epoch [{epoch+1}/{epochs}] | Train: {avg_train_loss:.2f} (Img: {avg_screen_loss:.2f}, KL: {avg_kld_loss:.2f}) | Val: {avg_val_loss:.2f}")

        # 儲存最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), best_model_path)
            # print(f"  -> New best model saved!")

        # --- [新增] 定期儲存模型 (Checkpoints) ---
        if (epoch + 1) % save_interval == 0:
            # 1. 儲存圖片
            save_reverse_reconstruction(model, device, vis_batch, epoch, vis_dir, sequence_length)
            
            # 2. 儲存 Checkpoint 模型
            ckpt_path = os.path.join(model_save_dir, f"checkpoint_epoch_{epoch+1}.pth")
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_train_loss,
            }, ckpt_path)
            print(f"  -> Checkpoint saved: {ckpt_path}")

# --- 主程式區塊 ---
if __name__ == '__main__':
    DATA_PATH = "pong_dataset_reverse_sequential.npz" 
    MODEL_SAVE_DIR = "checkpoints_reverse_vae_history"
    VISUALIZATION_DIR = "visualizations_reverse_vae_history"
    
    SEQUENCE_LENGTH = 3   
    LATENT_DIM = 256
    LEARNING_RATE = 0.0002
    BATCH_SIZE = 64
    EPOCHS = 600 # 建議多跑一點，因為 History Reconstruction 比較難學
    BETA = 0.8   
    SAVE_INTERVAL = 10
    VAL_SPLIT = 0.1

    BEST_MODEL_PATH = os.path.join(MODEL_SAVE_DIR, "best_reverse_model.pth")

    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    os.makedirs(VISUALIZATION_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- Reverse CVAE (History Reconstruction) ---")
    print(f"Device: {device}")
    
    if not os.path.exists(DATA_PATH):
        print(f"Error: Dataset not found at {DATA_PATH}")
    else:
        full_dataset = ReverseSequentialDataset(npz_path=DATA_PATH)
        
        val_size = int(len(full_dataset) * VAL_SPLIT)
        train_size = len(full_dataset) - val_size
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
        
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)
        
        vis_batch = next(iter(val_loader))

        model = ReverseConditionalVAE(latent_dim=LATENT_DIM, in_channels=4, out_channels=4).to(device)
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

        train_reverse(model, train_loader, val_loader, optimizer, device, EPOCHS, BETA,
                      SAVE_INTERVAL, MODEL_SAVE_DIR, BEST_MODEL_PATH,
                      vis_batch, VISUALIZATION_DIR, sequence_length=SEQUENCE_LENGTH)