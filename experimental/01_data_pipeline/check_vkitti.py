import os
import cv2
import matplotlib.pyplot as plt

base_path = '/home/ubuntu/Autonomous/data/supplement/vkitti'
scenes = ['Scene01', 'Scene02', 'Scene06', 'Scene18', 'Scene20']  # VKITTI 5 scenes
variants = ['clone', '15-deg-left', '15-deg-right', '30-deg-left', '30-deg-right', 'fog', 'morning', 'overcast', 'rain', 'sunset']

total_frames = 0
for scene in scenes:
    for var in variants:
        path = os.path.join(base_path, scene, var, 'frames', 'rgb', 'Camera_0')
        if os.path.exists(path):
            frames = len([f for f in os.listdir(path) if f.endswith('.jpg')])
            total_frames += frames
            print(f"{scene}/{var}: {frames} 帧")

print(f"总帧数: {total_frames}")  # 预期 ~21,000 帧

# 预览第一帧
first_img = os.path.join(base_path, 'Scene01', 'clone', 'frames', 'rgb', 'Camera_0', '00000.jpg')
if os.path.exists(first_img):
    img = cv2.imread(first_img)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.savefig('vkitti_sample.png')
    print("保存 vkitti_sample.png")
