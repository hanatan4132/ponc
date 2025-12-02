import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN_DQN(nn.Module):
    def __init__(self, input_shape, num_actions):
        super(CNN_DQN, self).__init__()
        # input_shape 會是 (frame_stack, height, width)，例如 (4, 84, 84)
        self.input_channels = input_shape[0]
        
        self.conv_layers = nn.Sequential(
            nn.Conv2d(self.input_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=0),
            nn.ReLU()
        )
        
        # 動態計算卷積層輸出大小
        dummy_input = torch.zeros(1, *input_shape)
        conv_output_size = self.conv_layers(dummy_input).view(1, -1).size(1)
        
        self.fc_layers = nn.Sequential(
            nn.Linear(conv_output_size, 512),
            nn.ReLU(),
            nn.Linear(512, num_actions)
        )
        
        print(f"CNN Input Shape: (1, {input_shape[0]}, {input_shape[1]}, {input_shape[2]})")
        print(f"卷積層輸出尺寸 (Flattened): {conv_output_size}")

    def forward(self, x):
        # 輸入的 state 是 uint8, 範圍 [0, 255]
        # 轉為 float 並正規化到 [0, 1]
        x = x.float() / 255.0
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1) # Flatten
        x = self.fc_layers(x)
        return x