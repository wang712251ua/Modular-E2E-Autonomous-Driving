import open3d as o3d
import numpy as np
import struct

input_path = "dataset_town10_skyscraper/sparse_pc.ply"
output_path = "dataset_town10_skyscraper/sparse_pc_fixed.ply"

print(f"🛠️ 正在物理强制转换: {input_path}")
pcd = o3d.io.read_point_cloud(input_path)

# 1. 提取坐标并强制转为 float32
pts = np.asarray(pcd.points).astype(np.float32)
num_points = pts.shape[0]

# 2. 提取或生成颜色并强制转为 uint8 (uchar)
if pcd.has_colors():
    colors = (np.asarray(pcd.colors) * 255).astype(np.uint8)
else:
    colors = np.full((num_points, 3), 128, dtype=np.uint8) # 默认灰色

# 3. 手写标准 PLY Header (强制指定 float)
header = f"""ply
format binary_little_endian 1.0
element vertex {num_points}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
end_header
"""

# 4. 物理组合二进制数据
print(f"💾 正在写入物理文件，总点数: {num_points}...")
with open(output_path, 'wb') as f:
    # 写入 Header
    f.write(header.encode('ascii'))
    
    # 构造数据：x(f4), y(f4), z(f4), r(u1), g(u1), b(u1)
    # 这种合并方式保证了每一行是 15 字节 (4+4+4+1+1+1)
    for i in range(num_points):
        # 写入 3 个 float32
        f.write(pts[i].tobytes())
        # 写入 3 个 uint8
        f.write(colors[i].tobytes())

print(f"✅ 转换完成！新文件已生成。")