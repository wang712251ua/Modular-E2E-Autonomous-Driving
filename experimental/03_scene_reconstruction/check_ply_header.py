# check_ply_header.py  （修复版）

ply_path = "dataset_town10_skyscraper/init_point_cloud.ply"

print("PLY 文件 header 内容：\n")

with open(ply_path, "rb") as f:
    line = f.readline().decode('ascii').strip()
    print(line)
    
    while line != "end_header":
        line = f.readline()
        # 如果已经到达二进制部分，decode 会失败，我们就停止
        try:
            line_text = line.decode('ascii').strip()
            print(line_text)
        except UnicodeDecodeError:
            print("<--- 二进制数据开始，这里以下是 vertex 二进制内容，无法 decode --->")
            break
        
        if line_text == "end_header":
            print("Header 结束，总共读取到 end_header")
            break
