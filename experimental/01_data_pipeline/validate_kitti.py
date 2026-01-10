import pykitti
import cv2
import matplotlib.pyplot as plt
import os
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # LiDAR 3D 预览

base_path = '/home/ubuntu/Autonomous/data/train'  # 调整为你的路径
date = '2011_09_26'
drives = ['0001', '0005', '0009', '0011', '0014', '0018', '0051', '0056', '0057', '0059']  # 你的 13 个 drive

for drive in drives:
    try:
        data_path = os.path.join(base_path, date, f"{date}_drive_{drive}_sync")
        if not os.path.exists(data_path):
            print(f"路径不存在: {data_path}")
            continue
        
        data = pykitti.raw(base_path, date, drive)
        # 把 generator 转成 list，这样既能 len()，也能后面复用
        oxts_list = list(data.oxts)
        velo_list = list(data.velo)

        print(f"Drive {drive}: 帧数 {len(data.timestamps)}, Oxts {len(oxts_list)}, Velodyne {len(velo_list)}")
        # print(f"Drive {drive}: 帧数 {len(data.timestamps)}, Oxts {len(data.oxts)}, Velodyne {len(data.velo)}")
        # print(f"Drive {drive}: 帧数 {len(data.cam0)}, Oxts {len(data.oxts)}, Velodyne {len(data.velo)}")
        
        # 可视化前 5 帧 cam0 (image_00)
        for i in range(min(5, len(data.timestamps))):
            # img = cv2.imread(data.get_cam0(i))
            # img = data.get_cam0(i)
            img_path = data.cam0_files[i]       # 新增：获取文件路径
            img = cv2.imread(img_path)          # 改动：让 OpenCV 自己读
            if img is None:
                print(f"Frame {i} 图像加载失败")
                continue
            plt.figure()
            plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            # plt.imshow(img, cmap='gray' if img.ndim == 2 else None)  # 自动判断灰度还是彩色
            plt.title(f"Drive {drive} Frame {i}")
            plt.savefig(f'drive_{drive}_frame_{i}.png')
            plt.close()
        
        # LiDAR 点云 3D 预览 (前 1 帧)
        # if len(data.velo) > 0:
        if len(velo_list) > 0:
            velo = velo_list[0]   # 第0帧点云
            # velo = data.get_velo(0)
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')
            ax.scatter(velo[:, 0], velo[:, 1], velo[:, 2], s=0.1)
            ax.set_title(f"Drive {drive} Velodyne Frame 0")
            plt.savefig(f'drive_{drive}_velo_0.png')
            plt.close()
    except Exception as e:
        print(f"Drive {drive} 错误: {e}")

print("完成！检查 .png 文件预览图像/点云。")
