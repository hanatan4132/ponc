import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
from itertools import cycle

# 匯入您現有的模型和 Dataset 定義
from traincvae import ConditionalVAE, GameDataset
from cVAEIMPOROVE import  ConditionalVAE_Improved 
# --- 1. 用於平衡數據抽樣的特殊 Dataset ---
class BalancedRewardDataset(Dataset):
    """
    這個 Dataset 會將數據集分離為 '有獎勵' 和 '無獎勵' 兩部分，
    以便我們能從中創建平衡的批次。
    """
    def __init__(self, npz_path, non_zero=True):
        data = np.load(npz_path)
        rewards = data['r_t_plus_1']

        # 根據 non_zero 標誌，找到對應樣本的索引
        if non_zero:
            self.indices = np.where(rewards != 0)[0]
            print(f"找到了 {len(self.indices)} 個獎勵不為零的樣本。")
        else:
            self.indices = np.where(rewards == 0)[0]
            print(f"找到了 {len(self.indices)} 個獎勵為零的樣本。")
        
        # 共享原始數據的引用，節省記憶體
        self.s_t = data['s_t']
        self.s_t_plus_1 = data['s_t_plus_1']
        self.a_t = data['a_t']
        self.r_t_plus_1 = data['r_t_plus_1']

    def __len__(self):
        return len(self.indices)

    def process_frame(self, frame):
        if frame.ndim == 3 and frame.shape[2] == 1:
            frame = frame.squeeze(2)
        return torch.from_numpy(frame).unsqueeze(0).float() / 255.0

    def __getitem__(self, idx):
        # 從我們篩選出的索引中獲取真實的數據索引
        true_idx = self.indices[idx]
        
        s_t_proc = self.process_frame(self.s_t[true_idx])
        s_t_plus_1_proc = self.process_frame(self.s_t_plus_1[true_idx])
        input_stack = torch.cat([s_t_proc, s_t_plus_1_proc], dim=0)
        
        action = torch.tensor([self.a_t[true_idx]], dtype=torch.float32)
        reward = torch.tensor([self.r_t_plus_1[true_idx]], dtype=torch.float32)
        
        return input_stack, action, reward


if __name__ == "__main__":
    # --- 微調超參數 ---
    # 選擇您要微調的模型類型
    CVAE_MODEL_TYPE = 'improved' 
    CVAE_LOSS_TYPE = 'mse'
    LATENT_DIM = 64
    
    # 指向您已經訓練好的、效果最好的 CVAE 模型
    PRETRAINED_CVAE_DIR = "checkpoints_vae_improved"
    PRETRAINED_CVAE_NAME = f"best_cvae_model_{CVAE_MODEL_TYPE}_{CVAE_LOSS_TYPE}_finetuned.pth"
    PRETRAINED_CVAE_PATH = os.path.join(PRETRAINED_CVAE_DIR, PRETRAINED_CVAE_NAME)
    
    # 微調後的模型儲存路徑
    FINETUNED_MODEL_NAME = f"best_cvae_model_{CVAE_MODEL_TYPE}_{CVAE_LOSS_TYPE}_finetuned.pth"
    FINETUNED_MODEL_PATH = os.path.join(PRETRAINED_CVAE_DIR, FINETUNED_MODEL_NAME)
    
    DATA_PATH = "pong_dataset_reward.npz"
    FT_LEARNING_RATE = 0.0001  # 微調時使用較小的學習率
    FT_EPOCHS = 50
    FT_BATCH_SIZE = 64       # 批次大小的一半將來自有獎勵樣本，一半來自無獎勵樣本

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用設備: {device}")
    
    # --- 1. 載入預訓練模型 ---
    print(f"正在從 '{PRETRAINED_CVAE_PATH}' 載入預訓練模型...")
    if not os.path.exists(PRETRAINED_CVAE_PATH):
        raise FileNotFoundError(f"找不到預訓練模型！請先運行 traincvae.py")

    if CVAE_MODEL_TYPE == 'improved':
        model = ConditionalVAE_Improved(latent_dim=LATENT_DIM).to(device)
    else:
        model = ConditionalVAE(latent_dim=LATENT_DIM).to(device)
    
    checkpoint = torch.load(PRETRAINED_CVAE_PATH, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print("模型載入成功。")

    # --- 2. 凍結除了 reward_predictor 以外的所有層 ---
    print("正在凍結編碼器和解碼器的權重...")
    for name, param in model.named_parameters():
        if 'reward_predictor' not in name:
            param.requires_grad = False
        else:
            param.requires_grad = True
            print(f"  - 將訓練層: {name}")

    # --- 3. 創建新的優化器，只包含需要訓練的參數 ---
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=FT_LEARNING_RATE)
    print("優化器已創建，只包含獎勵預測器的參數。")

    # --- 4. 準備平衡的數據載入器 ---
    non_zero_dataset = BalancedRewardDataset(DATA_PATH, non_zero=True)
    zero_dataset = BalancedRewardDataset(DATA_PATH, non_zero=False)
    
    # 批次大小各取一半
    half_batch = FT_BATCH_SIZE // 2
    non_zero_loader = DataLoader(non_zero_dataset, batch_size=63, shuffle=True, num_workers=4)
    zero_loader = DataLoader(zero_dataset, batch_size=1, shuffle=True, num_workers=4)
    
    # 使用 cycle 確保長度不同的 loader 可以配對
    zero_loader_cycle = cycle(zero_loader)

    # --- 5. 開始微調訓練 ---
    print("\n--- 開始微調獎勵預測器 ---")
    model.train() # 確保模型處於訓練模式
    
    for epoch in range(FT_EPOCHS):
        total_loss = 0
        
        # 迭代獎勵不為零的數據 (通常是較短的那個)
        for i, (non_zero_batch) in enumerate(non_zero_loader):
            # 從另一個 loader 取出一個批次
            zero_batch = next(zero_loader_cycle)
            
            # 合併批次
            input_stack = torch.cat([non_zero_batch[0], zero_batch[0]], dim=0).to(device)
            action = torch.cat([non_zero_batch[1], zero_batch[1]], dim=0).to(device)
            reward = torch.cat([non_zero_batch[2], zero_batch[2]], dim=0).to(device)
            
            # 前向傳播
            # 注意：因為編碼器已凍結，這裡的計算不會影響其權重
            _, pred_reward, _, _ = model(input_stack, action)
            
            # 只計算獎勵損失
            pred_reward_flat = pred_reward.view(-1)
            reward_flat = reward.view(-1)
            
            # 2. 计算每个样本的原始 MSE 损失
            per_sample_loss = (pred_reward_flat - reward_flat) ** 2
            
            # 3. 创建一个权重张量
            #    - 对真实奖赏不为零的样本，赋予高权重
            #    - 对真实奖赏为零的样本，权重为 1
            reward_weight = 100.0  # <--- 这是一个可以调整的超参数！
            weights = torch.ones_like(reward_flat)
            weights[reward_flat != 0] = reward_weight
            
            # 4. 计算加权后的平均损失
            loss = (per_sample_loss * weights).mean()
                        
            # 反向傳播和優化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        avg_loss = total_loss / len(non_zero_loader)
        print(f"Epoch [{epoch+1}/{FT_EPOCHS}], Loss: {avg_loss:.6f}")

    print("--- 微調完成 ---")

    # --- 6. 儲存微調後的模型 ---
    # 我們儲存整個模型的 state_dict，因為它包含了更新後的 reward_predictor 和未變的其它部分
    # 從原始 checkpoint 複製元數據
    final_checkpoint = checkpoint 
    final_checkpoint['model_state_dict'] = model.state_dict()
    
    torch.save(final_checkpoint, FINETUNED_MODEL_PATH)
    print(f"已將微調後的模型儲存至: {FINETUNED_MODEL_PATH}")

    # --- 7. 驗證微調效果 ---
    print("\n--- 正在驗證微調效果 ---")
    model.eval()
    with torch.no_grad():
        # 從有獎勵的數據中取樣
        val_inputs, val_actions, val_rewards = next(iter(non_zero_loader))
        val_inputs, val_actions = val_inputs.to(device), val_actions.to(device)

        _, pred_rewards, _, _ = model(val_inputs, val_actions)

        for i in range(len(val_rewards)):
            true_r = val_rewards[i].item()
            pred_r = pred_rewards[i].item()
            print(f"真實獎勵: {true_r:5.2f}  |  預測獎勵: {pred_r:8.5f}")