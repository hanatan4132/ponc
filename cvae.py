# --- START OF FILE cvae.py ---

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class ConditionalVAE(nn.Module):
    def __init__(self, latent_dim=64, num_actions=18, in_channels=2, out_channels=1, image_shape=(84, 84)):
        super(ConditionalVAE, self).__init__()
        self.latent_dim = latent_dim
        self.num_actions = num_actions
        
        # --- 編碼器 (Encoder) ---
        self.encoder_conv = nn.Sequential(
            # Input: (N, 2, 84, 84) -> 根據您的主檔案，尺寸是 128x128
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1), # -> (N, 32, 64, 64)
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1), # -> (N, 64, 32, 32)
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), # -> (N, 128, 16, 16)
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1), # -> (N, 256, 8, 8)
            nn.ReLU()
        )
        
        self.conv_out_size = self._get_conv_output_size(in_channels, image_shape)
        self.fc_mu = nn.Linear(self.conv_out_size, latent_dim)
        self.fc_log_var = nn.Linear(self.conv_out_size, latent_dim)

        # --- 解碼器 (Decoder) ---
        self.decoder_fc = nn.Linear(latent_dim + num_actions, self.conv_out_size)
        
        self.decoder_deconv = nn.Sequential(
            # Input: (N, 256, 8, 8)
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1), # -> (N, 128, 16, 16)
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1), # -> (N, 64, 32, 32)
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1), # -> (N, 32, 64, 64)
            nn.ReLU(),
            nn.ConvTranspose2d(32, out_channels, kernel_size=4, stride=2, padding=1), # -> (N, 1, 128, 128)
            nn.Sigmoid()
        )
        
        # <<< MODIFIED: 修改獎勵預測器為回歸頭 >>>
        # 輸出一個純量值，且沒有激活函數
        self.reward_predictor = nn.Sequential(
            nn.Linear(latent_dim + num_actions, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1) # 直接輸出一個值
        )


    def _get_conv_output_size(self, in_channels, image_shape):
        dummy_input = torch.zeros(1, in_channels, *image_shape)
        conv_output = self.encoder_conv(dummy_input)
        self.final_conv_shape = conv_output.shape[1:]
        return int(torch.prod(torch.tensor(self.final_conv_shape)))

    def encode(self, x):
        h = self.encoder_conv(x)
        h = h.contiguous().view(h.size(0), -1)
        return self.fc_mu(h), self.fc_log_var(h)

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, action_one_hot):
        z_action = torch.cat([z, action_one_hot], dim=1)
        h_decoder = self.decoder_fc(z_action)
        h_decoder = h_decoder.view(h_decoder.size(0), *self.final_conv_shape)
        predicted_screen = self.decoder_deconv(h_decoder)
        predicted_reward = self.reward_predictor(z_action)
        return predicted_screen, predicted_reward

    def forward(self, screen_stack, action_one_hot):
        mu, log_var = self.encode(screen_stack)
        z = self.reparameterize(mu, log_var)
        predicted_screen, predicted_reward = self.decode(z, action_one_hot)
        return predicted_screen, predicted_reward, mu, log_var

class CVAETrainer:
    def __init__(self, cvae_model, optimizer, num_actions, beta=0.2, device='cpu'):
        self.model = cvae_model
        self.optimizer = optimizer
        self.num_actions = num_actions
        self.beta = beta
        self.device = device

    # <<< MODIFIED: 修改損失函數以使用 MSE Loss 計算獎勵損失 >>>
    def loss_function(self, recon_x, x, recon_r, r, mu, log_var):
        # 圖像重建損失 (保持不變)
        BCE = F.binary_cross_entropy(recon_x, x, reduction='sum')
        
        # 獎勵預測損失 (從分類損失改為均方誤差損失)
        R_MSE = F.mse_loss(recon_r, r)
        
        # KL 散度 (保持不變)
        KLD = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
        
        return BCE + R_MSE + self.beta * KLD
    # <<< >>>

    def train_step(self, batch):
        states, actions, rewards, next_states, _ = batch
        
        # 準備 CVAE 輸入
        cvae_input_numpy = states[:, :, :, -2:]
        cvae_input_frames = torch.from_numpy(cvae_input_numpy).permute(0, 3, 1, 2).to(self.device)
        
        # 準備目標幀
        target_frame_numpy = next_states[:, :, :, -1:]
        target_frame = torch.from_numpy(target_frame_numpy).permute(0, 3, 1, 2).to(self.device)
        
        # 準備目標獎勵 (保持 float 類型，用於 MSE 計算)
        target_reward = torch.tensor(rewards, device=self.device, dtype=torch.float32).unsqueeze(1)
        
        # 準備動作
        action_one_hot = F.one_hot(torch.tensor(actions, dtype=torch.int64), num_classes=self.num_actions).float().to(self.device)
        
        # 模型前向傳播
        recon_frame, recon_reward, mu, log_var = self.model(cvae_input_frames, action_one_hot)
        
        # 計算損失
        loss = self.loss_function(recon_frame, target_frame, recon_reward, target_reward, mu, log_var)
        
        # 反向傳播與更新
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()