import os
import json
import argparse
import shutil
from pathlib import Path

# =========================
# 可调参数
# =========================
PASS_MIN = 280
PASS_MAX = 330
STRAIGHT_MIN = 280

# 【必要修改 1】扫描上限：必须覆盖最大的帧号，设为 2500 足够安全
SCAN_MAX_FRAMES = 2500 

# 【必要修改 2】ID生成：改为直接生成字符串，确保匹配文件名
def make_frame_id_str(cam_id: int, scene_id: int, ep: int, frame: int) -> str:
    # 对应格式: C SS EEEE FFFF
    return f"{cam_id}{scene_id:02d}{ep:04d}{frame:04d}"

# =========================
# 软链接 / 复制工具 (保持不变)
# =========================
def safe_symlink(src: Path, dst: Path, dry_run: bool):
    if dry_run: return
    if not dst.parent.exists(): dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists(): os.remove(dst) # 覆盖旧链接
    dst.symlink_to(src.resolve())

def safe_copy(src: Path, dst: Path, dry_run: bool):
    if dry_run: return
    if not dst.parent.exists(): dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)

# =========================
# 主逻辑
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, help="原始数据目录")
    parser.add_argument("--out", required=True, help="输出根目录")
    parser.add_argument("--dry-run", action="store_true", help="只统计，不执行")
    args = parser.parse_args()

    raw_dir = Path(args.raw)
    out_dir = Path(args.out)
    dry = args.dry_run

    raw_images = raw_dir / "images"
    raw_controls = raw_dir / "controls"
    manifest_path = raw_dir / "episodes_manifest.jsonl"

    clean_img = out_dir / "dataset_clean/images"
    clean_ctl = out_dir / "dataset_clean/controls"
    rej_img = out_dir / "dataset_rejected/images"
    rej_ctl = out_dir / "dataset_rejected/controls"

    if not dry:
        for d in [clean_img, clean_ctl, rej_img, rej_ctl]:
            d.mkdir(parents=True, exist_ok=True)

    clean_manifest = out_dir / "dataset_clean/manifest_clean.jsonl"
    rej_manifest = out_dir / "dataset_rejected/manifest_rejected.jsonl"

    keep_count = 0
    reject_count = 0

    print(f"🚀 开始清洗... (Raw: {raw_dir})")

    with open(manifest_path, "r") as f, \
         open(clean_manifest, "w") as f_clean, \
         open(rej_manifest, "w") as f_rej:

        for line in f:
            entry = json.loads(line)
            ep = entry["episode"]
            result = entry["result"]
            
            # 这里只读取数值用于判断长短，不再用于循环
            recorded_count = entry.get("frames_center", 0)

            # 1. 判断 Scene
            if result in ("PASS", "NO_EVENT"):
                scene_id = 1
            elif result == "STRAIGHT":
                scene_id = 2
            else:
                entry["reject_reason"] = "UNKNOWN_RESULT"
                if not dry: f_rej.write(json.dumps(entry) + "\n")
                reject_count += 1
                continue

            # 2. 筛选逻辑
            reject_reason = None
            if result == "NO_EVENT":
                reject_reason = "NO_EVENT"

            if reject_reason is None:
                if scene_id == 1:
                    if recorded_count < PASS_MIN: reject_reason = "TOO_SHORT"
                    elif recorded_count > PASS_MAX: reject_reason = "TOO_LONG"
                elif scene_id == 2:
                    if recorded_count < STRAIGHT_MIN: reject_reason = "TOO_SHORT"

            # 3. 确定目标路径
            target_img = clean_img if reject_reason is None else rej_img
            target_ctl = clean_ctl if reject_reason is None else rej_ctl
            target_manifest = f_clean if reject_reason is None else f_rej

            if reject_reason is not None:
                entry["reject_reason"] = reject_reason

            if not dry:
                target_manifest.write(json.dumps(entry) + "\n")

            # 4. 文件处理 (核心修复：扫描式查找)
            files_moved = 0
            for frame in range(SCAN_MAX_FRAMES):
                # 先检查 Center (Cam 1) 是否存在
                fid_str_c = make_frame_id_str(1, scene_id, ep, frame)
                src_path_c = raw_images / f"{fid_str_c}.jpg"
                
                if src_path_c.exists(): # 只有文件真的存在才处理
                    files_moved += 1
                    for cam_id in (1, 2, 3):
                        fid_str = make_frame_id_str(cam_id, scene_id, ep, frame)
                        
                        img_src = raw_images / f"{fid_str}.jpg"
                        ctl_src = raw_controls / f"{fid_str}.json"
                        
                        img_dst = target_img / f"{fid_str}.jpg"
                        ctl_dst = target_ctl / f"{fid_str}.json"

                        if img_src.exists(): safe_symlink(img_src, img_dst, dry)
                        if ctl_src.exists(): safe_copy(ctl_src, ctl_dst, dry)

            if reject_reason is None:
                keep_count += 1
                print(f"✅ EP {ep}: KEEP (Files: {files_moved})")
            else:
                reject_count += 1
                print(f"❌ EP {ep}: REJECT ({reject_reason})")

    print(f"======== 清洗完成 ========")
    print(f"保留: {keep_count} | 剔除: {reject_count}")
    print(f"模式: {'DRY-RUN' if dry else 'EXECUTE'}")

if __name__ == "__main__":
    main()