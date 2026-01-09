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
import random

# ================= 配置区域 =================
# 指向清洗后的数据根目录 (里面要有 images 和 controls 文件夹)
DATA_ROOT = "/home/ubuntu/Autonomous/data/dataset_final_train" 

BATCH_SIZE = 32         # 显存够可改 64
EPOCHS = 30
LR = 1e-4
SEQUENCE_LENGTH = 5     # LSTM 序列长度
VAL_SPLIT_RATIO = 0.1   # 10% 做验证集
# ===========================================

class E2EModel(nn.Module):
    def __init__(self):
        super(E2EModel, self).__init__()
        # 1. 特征提取: ResNet18
        resnet = models.resnet18(pretrained=True)
        self.features = nn.Sequential(*list(resnet.children())[:-1]) # 去掉最后分类层
        
        # 2. 时序处理: LSTM
        # input_size=512 (ResNet18 output), hidden_size=128
        self.lstm = nn.LSTM(input_size=512, hidden_size=128, num_layers=1, batch_first=True)
        
        # 3. 正则化: Dropout (防止过拟合)
        self.dropout = nn.Dropout(p=0.5)
        
        # 4. 决策层: 全连接
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            self.dropout,
            nn.Linear(64, 3) # 输出: Steer, Throttle, Brake
        )

    def forward(self, x):
        # x shape: (Batch, Seq_Len, C, H, W)
        b, s, c, h, w = x.size()
        
        # 展平 batch 和 sequence 维度给 CNN 处理图片
        x = x.view(b * s, c, h, w)
        feat = self.features(x) # -> (b*s, 512, 1, 1)
        feat = feat.view(b, s, -1) # -> (b, s, 512)
        
        # 喂给 LSTM
        lstm_out, _ = self.lstm(feat) # -> (b, s, 128)
        
        # 取序列最后一个时间步的输出
        last = lstm_out[:, -1, :] 
        
        return self.fc(last)

class CARLADataset(Dataset):
    def __init__(self, data_dir, transform=None, seq_len=5, mode='train', val_split_ratio=0.1):
        self.data_dir = data_dir
        self.transform = transform
        self.seq_len = seq_len
        
        # 1. 获取所有图片并解析 Episode ID
        print(f"正在扫描文件: {os.path.join(data_dir, 'images')} ...")
        all_files = sorted(glob.glob(os.path.join(data_dir, "images", "*.jpg")))
        
        if len(all_files) == 0:
            raise ValueError(f"错误: 在 {data_dir} 下没找到任何 jpg 图片！请检查路径。")

        episodes_dict = {}
        for fpath in all_files:
            fname = os.path.basename(fpath).split('.')[0]
            # 文件名解析: C(1) SS(2) EEEE(4) FFFF(4) -> 总长11位
            if len(fname) != 11:
                continue # 跳过异常命名的文件
                
            # 第3-7位是 Episode ID (0-based index: [3:7])
            ep_id = fname[3:7] 
            if ep_id not in episodes_dict:
                episodes_dict[ep_id] = []
            episodes_dict[ep_id].append(fpath)
            
        # 2. 划分训练/验证集 (按 Episode 隔离)
        sorted_ep_ids = sorted(episodes_dict.keys())
        random.seed(42) # 固定种子
        random.shuffle(sorted_ep_ids)
        
        val_count = int(len(sorted_ep_ids) * val_split_ratio)
        if val_count == 0 and len(sorted_ep_ids) > 1: val_count = 1 # 至少留一个做验证
        
        if mode == 'train':
            target_eps = sorted_ep_ids[val_count:]
        else:
            target_eps = sorted_ep_ids[:val_count]
            
        print(f"[{mode.upper()}] 加载 Episode 数量: {len(target_eps)}")

        # 3. 构建连续样本 (核心逻辑：处理断层)
        self.samples = [] 
        
        for ep in target_eps:
            files = sorted(episodes_dict[ep]) 
            cam_groups = {'1': [], '2': [], '3': []}
            
            # 分类到不同摄像头
            for f in files:
                fname = os.path.basename(f).split('.')[0]
                cam_id = fname[0]
                frame_id = int(fname[7:11]) # 提取 Frame ID (最后4位)
                cam_groups[cam_id].append((frame_id, f))
            
            # 对每个摄像头单独处理
            for c_id in cam_groups:
                # 按 Frame ID 排序
                data_list = sorted(cam_groups[c_id], key=lambda x: x[0])
                
                if len(data_list) < seq_len:
                    continue

                # 滑动窗口生成样本
                for i in range(len(data_list) - seq_len + 1):
                    current_window = data_list[i : i+seq_len]
                    
                    # === 关键：连续性检查 ===
                    is_continuous = True
                    for k in range(seq_len - 1):
                        curr_id = current_window[k][0]
                        next_id = current_window[k+1][0]
                        # 如果 ID 不是紧挨着的 (例如 266 -> 609)，则视为断层
                        if next_id != curr_id + 1:
                            is_continuous = False
                            break
                    
                    if is_continuous:
                        # 只保存文件路径，节省内存
                        self.samples.append([x[1] for x in current_window])

        print(f"[{mode.upper()}] 生成样本数 (Samples): {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_paths = self.samples[idx]
        img_seq = []
        
        # 读取 Label (取序列最后一张图的 Label)
        last_img_path = img_paths[-1]
        json_path = last_img_path.replace("images", "controls").replace(".jpg", ".json")
        
        try:
            with open(json_path, 'r') as f:
                data = json.load(f)
                # 归一化: Steer本身是-1~1不用动, Throttle/Brake是0~1
                label = torch.tensor([data['s'], data['t'], data['b']], dtype=torch.float32)
        except Exception as e:
            print(f"Error reading JSON: {json_path}")
            # 容错：给个默认值防止训练崩溃
            label = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)

        # 读取 Images Sequence
        for img_path in img_paths:
            img = cv2.imread(img_path)
            if img is None:
                img = np.zeros((224, 224, 3), dtype=np.uint8) # 黑屏容错
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            if self.transform:
                img = self.transform(img)
            img_seq.append(img)
            
        img_stack = torch.stack(img_seq) # (Seq, C, H, W)
        return img_stack, label

def main():
    print("🚀 开始训练... (设备检测中)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 数据增强
    train_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05), # 颜色抖动
        transforms.Resize((224, 224)), # ResNet 标准输入
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 加载数据集
    train_ds = CARLADataset(DATA_ROOT, transform=train_transform, seq_len=SEQUENCE_LENGTH, mode='train', val_split_ratio=VAL_SPLIT_RATIO)
    val_ds = CARLADataset(DATA_ROOT, transform=val_transform, seq_len=SEQUENCE_LENGTH, mode='val', val_split_ratio=VAL_SPLIT_RATIO)
    
    # 检查是否有数据
    if len(train_ds) == 0:
        print("❌ 错误：训练集样本数为 0。请检查数据目录或连续性逻辑。")
        return

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    # 初始化模型
    model = E2EModel().to(device)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    
    best_val_loss = float('inf')

    # 训练循环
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

        avg_train_loss = train_loss / len(train_loader)

        # 验证
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
        
        print(f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.5f} | Val Loss: {avg_val_loss:.5f}")

        # 保存最优模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            os.makedirs("weights", exist_ok=True)
            torch.save(model.state_dict(), "weights/best_e2e_final.pth")
            print("💾 模型已保存: weights/best_e2e_final.pth")

if __name__ == "__main__":
    main()