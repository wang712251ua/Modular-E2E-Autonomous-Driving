import os
import json
import glob
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from tqdm import tqdm

# ================= 配置 =================
# DATA_ROOT = "/home/ubuntu/Autonomous/data/dataset_e2e_smart_v2" 
DATA_ROOT = "/home/ubuntu/Autonomous/data/dataset_e2e_recovery_v2"
BATCH_SIZE = 64        # 增大 Batch Size 有助于稳健性
EPOCHS = 30            # 增加轮数，配合 Dropout
LR = 1e-4
SEQUENCE_LENGTH = 5 
# =======================================

class E2EModel(nn.Module):
    def __init__(self):
        super(E2EModel, self).__init__()
        resnet = models.resnet18(pretrained=True)
        self.features = nn.Sequential(*list(resnet.children())[:-1]) 
        self.lstm = nn.LSTM(input_size=512, hidden_size=128, num_layers=1, batch_first=True)
        
        # [新增] Dropout 层，防止过拟合
        self.dropout = nn.Dropout(p=0.5)
        
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            self.dropout, # 在全连接层也加 Dropout
            nn.Linear(64, 3) 
        )

    def forward(self, x):
        b, s, c, h, w = x.size()
        x = x.view(b * s, c, h, w)
        feat = self.features(x)
        feat = feat.view(b, s, -1)
        lstm_out, _ = self.lstm(feat)
        last = lstm_out[:, -1, :]
        return self.fc(last)

class CARLADataset(Dataset):
    def __init__(self, data_dir, transform=None, seq_len=5, mode='train', split_ratio=0.8):
        self.data_dir = data_dir
        self.transform = transform
        self.seq_len = seq_len
        
        all_images = sorted(glob.glob(os.path.join(data_dir, "images", "*.jpg")))
        all_controls = sorted(glob.glob(os.path.join(data_dir, "controls", "*.json")))
        
        # 按顺序切分
        split_idx = int(len(all_images) * split_ratio)
        if mode == 'train':
            self.images = all_images[:split_idx]
            self.controls = all_controls[:split_idx]
        else: 
            self.images = all_images[split_idx:]
            self.controls = all_controls[split_idx:]
            
        self.valid_indices = range(len(self.images) - seq_len)

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        img_seq = []
        target_idx = idx + self.seq_len - 1
        
        with open(self.controls[target_idx], 'r') as f:
            data = json.load(f)
            label = torch.tensor([data['steer'], data['throttle'], data['brake']], dtype=torch.float32)

        for i in range(self.seq_len):
            img_path = self.images[idx + i]
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # 这里的 transform 会包含数据增强
            if self.transform:
                img = self.transform(img)
            img_seq.append(img)
            
        img_stack = torch.stack(img_seq)
        return img_stack, label

def main():
    print("🚀 准备 E2E 训练 (V3: 增强泛化版)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # [新增] 强力数据增强 (仅用于训练集)
    train_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1), # 随机改颜色
        # transforms.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 2.0)), # 随机模糊
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 验证集不做增强，只做标准化
    val_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_ds = CARLADataset(DATA_ROOT, transform=train_transform, seq_len=SEQUENCE_LENGTH, mode='train')
    val_ds = CARLADataset(DATA_ROOT, transform=val_transform, seq_len=SEQUENCE_LENGTH, mode='val')
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=8)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=8)

    model = E2EModel().to(device)
    # 👇👇👇 [新增] 加载 V3 模型作为预训练权重 👇👇👇
    v3_path = "weights/best_e2e_v3.pth"
    if os.path.exists(v3_path):
        print(f"🔄 正在加载 V3 权重进行微调: {v3_path}")
        model.load_state_dict(torch.load(v3_path, map_location=device))
    else:
        print("⚠️ 未找到 V3 权重，将从头开始训练！")
    # 👆👆👆 =================================== 👆👆👆
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5) # 增加 weight_decay 防止过拟合
    
    best_loss = float('inf')

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for imgs, labels in loop:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        # 验证
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        
        print(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            os.makedirs("weights", exist_ok=True)
            torch.save(model.state_dict(), "weights/best_e2e_v4_recovery.pth")
            print("💾 Saved Best Model(V4 Recovery)!")

if __name__ == "__main__":
    main()