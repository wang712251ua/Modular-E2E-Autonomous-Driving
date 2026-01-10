import open3d as o3d
import numpy as np

pcd = o3d.io.read_point_cloud("dataset_town10_skyscraper/init_point_cloud.ply")
pts = np.asarray(pcd.points)

print("Point cloud stats:")
print("  num points:", pts.shape[0])
print("  min:", pts.min(axis=0))
print("  max:", pts.max(axis=0))
print("  std:", pts.std(axis=0))
