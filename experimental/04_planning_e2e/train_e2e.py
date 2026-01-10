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
# ⚠️ 确保这里指向 collect_e2e_nerf.py 生成的实际文件夹名
# DATA_ROOT = "/home/ubuntu/Autonomous/data/dataset_e2e_aggressive" 
DATA_ROOT = "/home/ubuntu/Autonomous/data/dataset_e2e_smart_v2" 
BATCH_SIZE = 32
EPOCHS = 30
LR = 1e-4
SEQUENCE_LENGTH = 5 
# =======================================

class E2EModel(nn.Module):
    def __init__(self):
        super(E2EModel, self).__init__()
        resnet = models.resnet18(pretrained=True)
        self.features = nn.Sequential(*list(resnet.children())[:-1]) 
        self.lstm = nn.LSTM(input_size=512, hidden_size=128, num_layers=1, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 3) 
        )

    def forward(self, x):
        batch_size, seq_len, c, h, w = x.size()
        c_in = x.view(batch_size * seq_len, c, h, w)
        feat = self.features(c_in) 
        feat = feat.view(batch_size, seq_len, -1) 
        lstm_out, _ = self.lstm(feat) 
        last_out = lstm_out[:, -1, :] 
        control = self.fc(last_out)
        return control

class CARLADataset(Dataset):
    def __init__(self, data_dir, transform=None, seq_len=5, mode='train', split_ratio=0.8):
        self.data_dir = data_dir
        self.transform = transform
        self.seq_len = seq_len
        
        # 获取所有图片并排序
        all_images = sorted(glob.glob(os.path.join(data_dir, "images", "*.jpg")))
        all_controls = sorted(glob.glob(os.path.join(data_dir, "controls", "*.json")))
        
        assert len(all_images) == len(all_controls), "图片和标签数量不匹配！"
        
        # ⚠️ 关键修改：按顺序切分，防止时间序列泄漏
        split_idx = int(len(all_images) * split_ratio)
        
        if mode == 'train':
            self.images = all_images[:split_idx]
            self.controls = all_controls[:split_idx]
        else: # validation
            self.images = all_images[split_idx:]
            self.controls = all_controls[split_idx:]
            
        # 有效索引：保证 idx + seq_len 不越界
        self.valid_indices = range(len(self.images) - seq_len)

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        img_seq = []
        target_idx = idx + self.seq_len - 1
        
        # 读取 Label
        with open(self.controls[target_idx], 'r') as f:
            data = json.load(f)
            label = torch.tensor([data['steer'], data['throttle'], data['brake']], dtype=torch.float32)

        # 读取 Image Sequence
        for i in range(self.seq_len):
            img_path = self.images[idx + i]
            # 使用 PIL 读取可能比 cv2 更适配 torchvision 的 transform，但 cv2 也没问题
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if self.transform:
                img = self.transform(img)
            else:
                img = torch.from_numpy(img).float() / 255.0
                img = img.permute(2, 0, 1)
            img_seq.append(img)
            
        img_stack = torch.stack(img_seq)
        return img_stack, label

def main():
    print("🚀 准备 E2E 训练 (ResNet + LSTM)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 简单的 transform
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # ⚠️ 关键修改：分别实例化 Train 和 Val 数据集
    print("正在加载数据...")
    train_ds = CARLADataset(DATA_ROOT, transform=transform, seq_len=SEQUENCE_LENGTH, mode='train')
    val_ds = CARLADataset(DATA_ROOT, transform=transform, seq_len=SEQUENCE_LENGTH, mode='val')
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    
    print(f"训练集: {len(train_ds)} 样本 | 验证集: {len(val_ds)} 样本")

    model = E2EModel().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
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
            torch.save(model.state_dict(), "weights/best_e2e.pth")
            print("💾 最佳模型已保存!")

    print("🎉 训练完成！")

if __name__ == "__main__":
    main()
