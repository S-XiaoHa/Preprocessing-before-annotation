import json
import numpy as np
import os

def main():
    # 定义输入和输出文件路径
    input_file = 'utils/sensor_to_base copy.json'
    output_file = 'utils/base_to_sensor copy.json'

    # 检查输入文件是否存在
    if not os.path.exists(input_file):
        print(f"错误: 找不到输入文件 {input_file}")
        return

    # 读取 sensor_to_base JSON 数据
    with open(input_file, 'r', encoding='utf-8') as f:
        sensor_to_base_data = json.load(f)

    base_to_sensor_data = {}

    # 遍历每个雷达/相机的外参矩阵
    for sensor_name, matrix in sensor_to_base_data.items():
        # 将嵌套列表转换为 numpy 的 4x4 矩阵 (使用 float64 保证精度)
        np_matrix = np.array(matrix, dtype=np.float64)
        print(f"原始 {sensor_name} 的矩阵:\n{np_matrix}\n")
        
        try:
            # 计算逆矩阵
            inv_matrix = np.linalg.inv(np_matrix)
            print(f"逆矩阵 {sensor_name}:\n{inv_matrix}\n")  # 输出逆矩阵以供调试
            
            # 将 numpy 数组转回 Python 的基础列表结构，以便于保存为 JSON
            base_to_sensor_data[sensor_name] = inv_matrix.tolist()
            print(f"成功计算 {sensor_name} 的逆矩阵。")
        except np.linalg.LinAlgError:
            print(f"错误: {sensor_name} 的矩阵不可逆！")

    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    # 将计算好的逆矩阵写入输出文件
    with open(output_file, 'w', encoding='utf-8') as f:
        # indent=4 让输出的 JSON 文件具有良好的可读性
        json.dump(base_to_sensor_data, f, indent=4)
        
    print(f"\n全部计算完成！结果已保存至: {output_file}")

if __name__ == '__main__':
    main()