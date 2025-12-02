import numpy as np
import matplotlib.pyplot as plt
import os
import random

# --- 設定 ---
DATASET_PATH = "pong_dataset.npz"  # 資料集路徑
NUM_SAMPLES_TO_SHOW = 5             # 要隨機顯示的樣本數量

def inspect_dataset(path, num_samples):
    """
    載入 .npz 資料集，並檢視其內容與獎勵分布。
    """
    # 1. 檢查檔案是否存在
    if not os.path.exists(path):
        print(f"❌ 找不到資料集檔案: {path}")
        return

    # 2. 載入資料
    try:
        data = np.load(path)
    except Exception as e:
        print(f"載入檔案時發生錯誤: {e}")
        return

    # 3. 檢查必要的鍵
    required_keys = ['s_t', 's_t_plus_1', 's_t_plus_2', 'a_t', 'r_t_plus_1']
    if not all(key in data.files for key in required_keys):
        print("\n❌ 資料集缺少必要鍵，請檢查資料內容。")
        print(f"應包含: {required_keys}")
        print(f"實際包含: {list(data.files)}")
        return

    # 4. 顯示基本資訊
    num_total_samples = len(data['a_t'])
    print("--- 資料集資訊 ---")
    print(f"檔案路徑: {path}")
    print(f"總樣本數: {num_total_samples}")
    print(f"s_t 形狀: {data['s_t'].shape}")
    print(f"可用鍵: {list(data.files)}")
    print("-" * 30)

    # 5. 顯示獎勵統計
    rewards = data['r_t_plus_1']
    print("\n--- 獎勵統計 ---")
    print(f"最小值: {np.min(rewards):.4f}")
    print(f"最大值: {np.max(rewards):.4f}")
    print(f"平均值: {np.mean(rewards):.4f}")
    print(f"中位數: {np.median(rewards):.4f}")
    print(f"非零獎勵數量: {(rewards != 0).sum()} / {len(rewards)}")
    
    # 6. 繪製獎勵分布直方圖
    plt.figure(figsize=(8, 4))
    plt.hist(rewards, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
    plt.title("Reward Distribution")
    plt.xlabel("Reward Value")
    plt.ylabel("Frequency")
    plt.grid(alpha=0.3)
    plt.show()

    # 7. 隨機抽樣視覺化狀態
    if num_total_samples == 0:
        print("❌ 資料集中沒有樣本，無法進行繪圖。")
        return

    indices_to_show = random.sample(range(num_total_samples), min(num_samples, num_total_samples))
    print(f"\n將顯示索引為 {indices_to_show} 的 {len(indices_to_show)} 個隨機樣本...")

    for i, idx in enumerate(indices_to_show):
        s_t = data['s_t'][idx]
        s_t_plus_1 = data['s_t_plus_1'][idx]
        s_t_plus_2 = data['s_t_plus_2'][idx]
        action = data['a_t'][idx]
        reward = data['r_t_plus_1'][idx]

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        fig.suptitle(
            f"樣本 #{i+1} (索引: {idx}) | 動作 a_t: {action} | 獎勵 r_t+1: {reward:.4f}",
            fontsize=14
        )

        axes[0].imshow(s_t, cmap='gray')
        axes[0].set_title("s_t")
        axes[0].axis('off')

        axes[1].imshow(s_t_plus_1, cmap='gray')
        axes[1].set_title("s_t+1")
        axes[1].axis('off')

        axes[2].imshow(s_t_plus_2, cmap='gray')
        axes[2].set_title("s_t+2")
        axes[2].axis('off')

        plt.tight_layout(rect=[0, 0.03, 1, 0.9])
        plt.show()

def show_reward_one_samples(path, num_to_show=20):
    """
    顯示指定數量的 reward == 1 樣本。
    """
    if not os.path.exists(path):
        print(f"❌ 找不到資料集檔案: {path}")
        return

    data = np.load(path)
    rewards = data['r_t_plus_1']
    indices = np.where(rewards == 10.0)[0]

    if len(indices) == 0:
        print("⚠️ 資料集中沒有 reward == 1 的樣本。")
        return

    print(f"✅ 找到 {len(indices)} 個 reward == 1 的樣本。")
    num_show = min(num_to_show, len(indices))
    indices_to_show = random.sample(list(indices), num_show)

    print(f"將顯示 {num_show} 個 reward == 1 的樣本...")

    for i, idx in enumerate(indices_to_show):
        s_t = data['s_t'][idx]
        s_t_plus_1 = data['s_t_plus_1'][idx]
        s_t_plus_2 = data['s_t_plus_2'][idx]
        action = data['a_t'][idx]
        reward = data['r_t_plus_1'][idx]

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        fig.suptitle(
            f"reward == 1 樣本 #{i+1} (索引: {idx}) | 動作 a_t: {action} | 獎勵 r_t+1: {reward}",
            fontsize=14
        )

        axes[0].imshow(s_t, cmap='gray')
        axes[0].set_title("s_t")
        axes[0].axis('off')

        axes[1].imshow(s_t_plus_1, cmap='gray')
        axes[1].set_title("s_t+1")
        axes[1].axis('off')

        axes[2].imshow(s_t_plus_2, cmap='gray')
        axes[2].set_title("s_t+2")
        axes[2].axis('off')

        plt.tight_layout(rect=[0, 0.03, 1, 0.9])
        plt.show()


if __name__ == "__main__":
    #inspect_dataset(DATASET_PATH, NUM_SAMPLES_TO_SHOW)
    show_reward_one_samples(DATASET_PATH, num_to_show=20)
