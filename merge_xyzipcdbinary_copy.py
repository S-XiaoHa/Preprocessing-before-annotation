import numpy as np
import json
import os
import argparse

# ---------------- 配置区域 ----------------
LIDAR_MAP = {
    # "文件夹名称": "final-extrinsic.json 中的 Key"
    "IV_MID": "IV_MID",  
    "LIDAR_LEFT": "LIDAR_LEFT",  
    "LIDAR_RIGHT": "LIDAR_RIGHT",
    "IV_LEFT": "IV_LEFT",  
    "IV_RIGHT": "IV_RIGHT",   
}
# ----------------------------------------

def load_json(file_path):
    with open(file_path, "r") as f:
        return json.load(f)

def read_pcd_with_intensity(file_path):
    """
    读取 PCD 文件并保留强度信息 (支持 ASCII 和 Binary 格式)
    返回: numpy array (N, 4) -> [x, y, z, intensity]
    """
    if not os.path.exists(file_path):
        return np.zeros((0, 4), dtype=np.float32)

    with open(file_path, 'rb') as f:
        header = []
        while True:
            line = f.readline().decode('utf-8').strip()
            header.append(line)
            if line.startswith('DATA'):
                break
        
        # 解析 Header
        data_type = 'ascii'
        num_points = 0
        for line in header:
            if line.startswith('DATA'):
                data_type = line.split()[-1]
            if line.startswith('POINTS'):
                num_points = int(line.split()[1])
        
        if data_type == 'ascii':
            data = np.loadtxt(f, dtype=np.float32)
            if data.ndim == 1: data = data.reshape(1, -1)
            # 兼容只有 XYZ 的情况
            if data.shape[1] == 3:
                data = np.hstack((data, np.zeros((data.shape[0], 1))))
            return data[:, :4]
            
        elif data_type == 'binary':
            content = f.read()
            # 假设 float32 x 4 (x, y, z, i)
            expected_floats = num_points * 4 
            if len(content) >= expected_floats * 4:
                data = np.frombuffer(content, dtype=np.float32)
                data = data.reshape(-1, 4)
                return data
            else:
                # 尝试只读 xyz
                data = np.frombuffer(content, dtype=np.float32)
                data = data.reshape(-1, 3)
                return np.hstack((data, np.zeros((data.shape[0], 1))))
        else:
            print(f"[Error] Unsupported PCD data type: {data_type}")
            return np.zeros((0, 4), dtype=np.float32)

def save_pcd_with_intensity(points, file_path):
    """
    保存为 Binary PCD，包含 intensity (x, y, z, i)
    """
    num_points = len(points)
    
    header = f"""# .PCD v0.7 - Point Cloud Data file format
VERSION 0.7
FIELDS x y z intensity
SIZE 4 4 4 4
TYPE F F F F
COUNT 1 1 1 1
WIDTH {num_points}
HEIGHT 1
VIEWPOINT 0 0 0 1 0 0 0
POINTS {num_points}
DATA binary
"""
    with open(file_path, 'wb') as f:
        f.write(header.encode('ascii'))
        if num_points > 0:
            f.write(points.astype(np.float32).tobytes())
            
    print(f"已保存(Binary): {file_path} (点数: {num_points})")

def apply_transform_numpy(points, matrix):
    """对点云进行刚体变换 (N,4) -> (N,4)"""
    if len(points) == 0:
        return points
    
    xyz = points[:, :3]
    intensity = points[:, 3:]
    
    # 构造齐次坐标
    ones = np.ones((xyz.shape[0], 1))
    xyz_homo = np.hstack((xyz, ones))
    
    # 变换: (T * P^T)^T
    xyz_transformed = np.dot(matrix, xyz_homo.T).T
    
    return np.hstack((xyz_transformed[:, :3], intensity))

def crop_lidar_points(points, lidar_key):
    """
    根据雷达类型，对转换到 base_link 后的点云进行角度剪裁。
    使用 numpy 向量化操作加速。
    """
    if len(points) == 0:
        return points
        
    # 提取 x 和 y 坐标
    x = points[:, 0]
    y = points[:, 1]
    
    # 按照提供的 C++ 逻辑计算角度：atan2(x, y) * 180 / PI
    # 注意: np.arctan2 参数顺序为 (x1, x2)，对应 C++ 的 atan2(x, y) 就是 np.arctan2(x, y)
    anglet = np.degrees(np.arctan2(x, y))
    
    # 负数角度加 360 (对应: if(anglet < 0) anglet += 360)
    anglet = np.where(anglet < 0, anglet + 360, anglet)
    
    # 根据雷达类型生成布尔掩码 (Mask)
    if lidar_key == "LIDAR_LEFT":
        # 对应 C++: if ((anglet < 245 || anglet > 270)) continue; 
        # 意味着保留 >= 245 且 <= 270 的点
        mask = (anglet >= 245) & (anglet <= 270)
        return points[mask]
        
    elif lidar_key == "LIDAR_RIGHT":
        # 对应 C++: if ((anglet > 295 || anglet < 270)) continue;
        # 意味着保留 >= 270 且 <= 295 的点
        mask = (anglet >= 270) & (anglet <= 295)
        return points[mask]
        
    else:
        # 其他雷达不做裁剪，直接返回
        return points

def merge_lidars(timestamp, scene_dir, extrinsic_data):
    merged_points_list = []
    
    for folder_name, json_key in LIDAR_MAP.items():
        # 拼接读取路径
        pcd_path = os.path.join(scene_dir, folder_name, f"{timestamp}.pcd")
        
        # 1. 读取 (保留强度)
        points = read_pcd_with_intensity(pcd_path)
        if len(points) == 0:
            continue
            
        # 2. 变换 (直接变换到 Base_link)
        if json_key in extrinsic_data:
            trans_matrix = np.array(extrinsic_data[json_key])
            points_transformed = apply_transform_numpy(points, trans_matrix)
            
            # ---> 3. 新增: 根据雷达进行特定角度裁剪 <---
            points_cropped = crop_lidar_points(points_transformed, json_key)
            
            # 将裁剪后的点云加入合并列表
            merged_points_list.append(points_cropped)
        else:
            print(f"[Error] JSON中找不到Key: {json_key}")

    # 4. 合并与保存
    if merged_points_list:
        final_points = np.vstack(merged_points_list)
        
        # 输出路径为 lidar_point_cloud_0
        output_dir = os.path.join(scene_dir, "lidar_point_cloud_0")
        os.makedirs(output_dir, exist_ok=True)
        
        save_path = os.path.join(output_dir, f"{timestamp}.pcd")
        save_pcd_with_intensity(final_points, save_path)
    else:
        print(f"Timestamp {timestamp}: 没有读取到任何雷达数据")

def main():
    parser = argparse.ArgumentParser(description="合并多雷达点云到 Base_link, 剪裁特定角度并保留强度 (Binary Output)")
    parser.add_argument('--path', type=str, default='/home/liujie/xbzl/xbzl_annotation/bag_20260507_01/bag_20260507_173542/parise', help='场景路径，例如 scene_1')
    parser.add_argument('--extrinsic', type=str, default='utils/sensor_to_base copy.json', help='外参文件路径')
    args = parser.parse_args()
    
    scene_dir = args.path
    
    # 加载外参
    if not os.path.exists(args.extrinsic):
        print(f"Error: 找不到外参文件 {args.extrinsic}")
        return
    extrinsic_data = load_json(args.extrinsic)
    
    # 确定主雷达目录以获取时间戳 (这里默认拿 LIDAR_MAP 里的第一个文件夹)
    main_lidar_folder = list(LIDAR_MAP.keys())[0]
    lidar_path = os.path.join(scene_dir, main_lidar_folder)
    
    if not os.path.exists(lidar_path):
        print(f"Error: 主雷达目录不存在: {lidar_path}. 请检查 LIDAR_MAP 配置。")
        return

    # 获取所有时间戳
    timestamps = sorted([f.split('.')[0] for f in os.listdir(lidar_path) if f.endswith('.pcd')])
    
    print(f"开始处理 {len(timestamps)} 帧数据...")
    print(f"输入目录: {scene_dir}")
    print(f"输出目录: {os.path.join(scene_dir, 'lidar_point_cloud_0')} (Binary Format)")
    
    for ts in timestamps:
        merge_lidars(ts, scene_dir, extrinsic_data)
        
    print("处理完成。")

if __name__ == '__main__':
    main()