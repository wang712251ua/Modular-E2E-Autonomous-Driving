import json
import os
import glob
import numpy as np
import cv2 # 🌟 V11: 新增，用于绘制图像

print("[V11 DEBUG] 正在导入库...")
try:
    import cv2
    print("[V11 DEBUG] 成功导入 cv2 (OpenCV)")
except ImportError:
    print("[V11 DEBUG] 致命错误：未找到 'opencv-python'。请运行 'pip install opencv-python-headless'")
    exit()


# --- 1. 配置 ---
VAL_RUN_DIR = 'runs/detect/final_model_analysis/'
GT_LABEL_DIR = 'data/yolo_data_eval/labels/val/'
VAL_IMAGE_DIR = 'data/yolo_data_eval/images/val/'
IMG_WIDTH = 1242.0
IMG_HEIGHT = 375.0
GT_CLASS_ID_TO_ANALYZE = 3 # 3 = Pedestrian
IOU_THRESHOLD = 0.50

# 🌟 V11: 新增输出目录
OUTPUT_MISSES_DIR = 'runs/detect/analysis_missed_pedestrians/'

AREA_THRESHOLDS = {
    'small': 1024,   # 32x32 像素以下
    'medium': 4096,  # 64x64 像素以下
    'large': 9999999 # 超过 64x64
}

# (V6/V10 逻辑：加载 GT)
def load_gt_boxes(gt_dir, image_dir, class_id_to_find):
    gt_boxes_map = {}
    gt_base_names_by_index = []
    img_files = sorted(
        glob.glob(os.path.join(image_dir, '*.png')) +
        glob.glob(os.path.join(image_dir, '*.jpg'))
    )
    if not img_files:
        print(f"错误：在 {image_dir} 中未找到任何 .png 或 .jpg 图像文件。")
        return {}, []
    print(f"[V11 DEBUG] 成功找到 {len(img_files)} 个验证集图像。")

    for idx, img_file in enumerate(img_files):
        base_name = os.path.splitext(os.path.basename(img_file))[0]
        gt_base_names_by_index.append(base_name)
        label_path = os.path.join(gt_dir, f"{base_name}.txt")
        boxes = []
        try:
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if int(parts[0]) == class_id_to_find: 
                        boxes.append([float(p) for p in parts[1:]])
        except FileNotFoundError:
            pass
        gt_boxes_map[base_name] = boxes
    return gt_boxes_map, gt_base_names_by_index

# (V10 逻辑：加载所有 Preds)
def load_all_predictions(json_path, gt_base_names_by_index):
    print(f"[V11 DEBUG] 正在加载 'predictions.json'...")
    with open(json_path, 'r') as f:
        preds = json.load(f)
    print(f"[V11 DEBUG] 'predictions.json' 加载成功。")
    pred_boxes_map = {}
    for p in preds:
        base_name = None
        if 'file_name' in p and p['file_name'] is not None:
             base_name = os.path.splitext(p['file_name'])[0]
        else:
             try:
                 base_name = gt_base_names_by_index[p['image_id']]
             except (IndexError, KeyError):
                 continue
        if base_name is None:
            continue
        if base_name not in pred_boxes_map:
            pred_boxes_map[base_name] = []
        if p['score'] > 0.1: 
            pred_boxes_map[base_name].append( (p['bbox'], p['category_id']) )
    return pred_boxes_map

def get_box_area(box_norm):
    w_px = box_norm[2] * IMG_WIDTH
    h_px = box_norm[3] * IMG_HEIGHT
    return w_px * h_px

# 🌟 V11: 新增一个 helper 函数
def get_size_category(box_norm):
    area = get_box_area(box_norm)
    if area < AREA_THRESHOLDS['small']:
        return 'small'
    elif area < AREA_THRESHOLDS['medium']:
        return 'medium'
    else:
        return 'large'

def box_iou_coco(box1_coco, box2_norm):
    # ... (此函数无需修改，保持 V10 不变)
    b1_x1, b1_y1, b1_w, b1_h = box1_coco
    b1_x2, b1_y2 = b1_x1 + b1_w, b1_y1 + b1_h
    b1_area = b1_w * b1_h
    b2_cx_px = box2_norm[0] * IMG_WIDTH
    b2_cy_px = box2_norm[1] * IMG_HEIGHT
    b2_w_px = box2_norm[2] * IMG_WIDTH
    b2_h_px = box2_norm[3] * IMG_HEIGHT
    b2_x1 = b2_cx_px - b2_w_px / 2
    b2_y1 = b2_cy_px - b2_h_px / 2
    b2_x2 = b2_cx_px + b2_w_px / 2
    b2_y2 = b2_cy_px + b2_h_px / 2
    b2_area = b2_w_px * b2_h_px
    inter_x1 = max(b1_x1, b2_x1)
    inter_y1 = max(b1_y1, b2_y1)
    inter_x2 = min(b1_x2, b2_x2)
    inter_y2 = min(b1_y2, b2_y2)
    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    if inter_area == 0:
        return 0.0
    union_area = b1_area + b2_area - inter_area
    return inter_area / union_area

def main():
    print("--- 启动行人漏检分析 (mAP 假设验证) V11 (可视化版) ---")
    
    gt_boxes_map, gt_base_names_by_index = load_gt_boxes(GT_LABEL_DIR, VAL_IMAGE_DIR, GT_CLASS_ID_TO_ANALYZE)
    
    if not gt_base_names_by_index:
        print(f"错误：未能从 {VAL_IMAGE_DIR} 加载任何图像文件。分析终止。")
        return
        
    all_pred_boxes_map = load_all_predictions(os.path.join(VAL_RUN_DIR, 'predictions.json'), gt_base_names_by_index)

    # 🌟 V11 修正：存储 (gt_box, base_name)
    false_negatives = [] # 漏检 (FN)
    
    # (V10 匹配循环)
    for base_name, gt_boxes in gt_boxes_map.items():
        if not gt_boxes:
            continue 
        pred_boxes_tuples = all_pred_boxes_map.get(base_name, [])
        for gt_box in gt_boxes:
            best_iou = 0
            for (pred_box_coco, pred_category_id) in pred_boxes_tuples:
                iou = box_iou_coco(pred_box_coco, gt_box)
                if iou > best_iou:
                    best_iou = iou
            
            if best_iou < IOU_THRESHOLD:
                # 🌟 V11 修正：存储元组
                false_negatives.append( (gt_box, base_name) )

    print(f"\n--- 自动分析报告 (GT ID: {GT_CLASS_ID_TO_ANALYZE}) ---")
    print(f"在 {len(gt_boxes_map)} 张图像中，总共漏检了 {len(false_negatives)} 个行人 (False Negatives)。")
    print(f"(交叉验证：您的混淆矩阵显示漏检了 39 个行人。)")
    
    # --- 🌟 V11: 可视化漏检图像 ---
    print(f"\n[V11 可视化] 正在创建 {len(false_negatives)} 张漏检图像...")
    os.makedirs(OUTPUT_MISSES_DIR, exist_ok=True)
    
    missed_by_size = {'small': 0, 'medium': 0, 'large': 0}
    
    for (gt_box, base_name) in false_negatives:
        size_str = get_size_category(gt_box)
        missed_by_size[size_str] += 1
        
        # 1. 找到原始图像
        # (我们必须在 .png 和 .jpg 中搜索)
        img_path_png = os.path.join(VAL_IMAGE_DIR, f"{base_name}.png")
        img_path_jpg = os.path.join(VAL_IMAGE_DIR, f"{base_name}.jpg")
        
        img_path = ""
        if os.path.exists(img_path_png):
            img_path = img_path_png
        elif os.path.exists(img_path_jpg):
            img_path = img_path_jpg
        else:
            print(f"  警告：找不到 {base_name} 的原始图像。")
            continue
            
        img = cv2.imread(img_path)

        # 2. 反归一化 GT 框
        cx_norm, cy_norm, w_norm, h_norm = gt_box
        cx = cx_norm * IMG_WIDTH
        cy = cy_norm * IMG_HEIGHT
        w = w_norm * IMG_WIDTH
        h = h_norm * IMG_HEIGHT
        
        x1 = int(cx - w/2)
        y1 = int(cy - h/2)
        x2 = int(cx + w/2)
        y2 = int(cy + h/2)

        # 3. 绘制红色矩形
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2) # (B, G, R) -> 红色

        # 4. 保存
        save_path = os.path.join(OUTPUT_MISSES_DIR, f"FN_{size_str}_{base_name}.png")
        cv2.imwrite(save_path, img)

    print(f"[V11 可视化] 图像保存完毕于: {OUTPUT_MISSES_DIR}")
    # ---------------------------------

    print("\n漏检行人按面积（距离）分类：")
    print(f"  - {missed_by_size['small']} 个是 '小型' (面积 < {AREA_THRESHOLDS['small']} px) -> (远距离/小目标)")
    print(f"  - {missed_by_size['medium']} 个是 '中型' (面积 < {AREA_THRESHOLDS['medium']} px)")
    print(f"  - {missed_by_size['large']} 个是 '大型' (面积 > {AREA_THRESHOLDS['medium']} px) -> (近距离危险!)")

if __name__ == '__main__':
    print("[V11 DEBUG] 脚本开始执行 (if __name__ == '__main__')。")
    main()
    print("[V11 DEBUG] 脚本执行完毕。")