import os
import shutil
import bisect

# ================== 配置区域 ==================
BASE_DIR = "/home/liujie/xbzl/xbzl_annotation/bag_20260507_01/bag_20260507_173542/parise"
TARGET_DIR = "/home/liujie/xbzl/xbzl_annotation/bag_20260507_01/bag_20260507_173542/parise_sec_aligned"

SENSOR_DIRS = [
    "CAM_FRONTMID", "CAM_FRONTDOWN", 
    "CAM_LEFTUP", "CAM_LEFTDOWN", 
    "CAM_RIGHTUP", "CAM_RIGHTDOWN", 
    "LIDAR_RIGHT", "LIDAR_LEFT",
    "IV_MID", "IV_LEFT", "IV_RIGHT"
]

MAIN_SENSOR = "IV_RIGHT" 

# 容忍的时间差阈值（单位：毫秒）
THRESHOLD_MS = 500  
THRESHOLD_NS = THRESHOLD_MS * 1_000_000  

VALID_EXTS = ('.pcd', '.png', '.json', '.jpg')
REPORT_FILE = "alignment_report.txt" # 校验日志输出路径
# ============================================

def extract_nano_timestamps(folder):
    if not os.path.exists(folder):
        print(f"⚠️ 警告：文件夹不存在 {folder}")
        return []
    
    data = []
    for f in os.listdir(folder):
        ext = os.path.splitext(f)[1].lower()
        if not ext.endswith(VALID_EXTS):
            continue
        
        basename = os.path.splitext(f)[0]
        ts_str = basename.split('_')[0] if '_' in basename else basename
        
        if ts_str.isdigit():
            data.append((int(ts_str), f, ext))
    
    data.sort(key=lambda x: x[0])
    return data

def find_closest_frame(target_ts, sensor_data, sensor_keys):
    if not sensor_data:
        return None
    pos = bisect.bisect_left(sensor_keys, target_ts)
    if pos == 0:
        return sensor_data[0]
    if pos == len(sensor_data):
        return sensor_data[-1]
    
    before, after = sensor_data[pos - 1], sensor_data[pos]
    if target_ts - before[0] <= after[0] - target_ts:
        return before
    return after

def main():
    print("=" * 60)
    print(f"🔍 第一阶段：多传感器纳秒级对齐逻辑校验 (阈值: {THRESHOLD_MS} ms)")
    print("=" * 60)

    all_sensor_data = {}
    all_sensor_keys = {}
    
    for sensor in SENSOR_DIRS:
        folder = os.path.join(BASE_DIR, sensor)
        data = extract_nano_timestamps(folder)
        all_sensor_data[sensor] = data
        all_sensor_keys[sensor] = [item[0] for item in data]
        print(f"📦 {sensor}: 加载了 {len(data)} 个文件")

    if MAIN_SENSOR not in all_sensor_data or not all_sensor_data[MAIN_SENSOR]:
        print(f"❌ 错误: 主传感器 {MAIN_SENSOR} 无数据。")
        return

    main_data = all_sensor_data[MAIN_SENSOR]
    aligned_frames = []
    
    # 记录详细对齐信息的字符串列表
    report_lines = []
    report_lines.append(f"=== 多传感器时间对齐校验报告 ===")
    report_lines.append(f"主传感器: {MAIN_SENSOR}")
    report_lines.append(f"匹配阈值: {THRESHOLD_MS} ms\n")

    for main_ts, main_fname, main_ext in main_data:
        frame_mapping = {MAIN_SENSOR: (main_fname, main_ext)}
        is_valid_frame = True
        
        # 暂存当前帧的校验文本
        current_frame_report = [f"\n🎯 主传感器基准时间: {main_ts} -> 最终将命名为: {str(main_ts)[:10]}"]
        current_frame_report.append(f"   [ {MAIN_SENSOR} ] 原始文件: {main_fname} (偏差: 0.00 ms)")

        for sensor in SENSOR_DIRS:
            if sensor == MAIN_SENSOR: continue
            
            closest = find_closest_frame(main_ts, all_sensor_data[sensor], all_sensor_keys[sensor])
            if closest is None:
                is_valid_frame = False
                break
                
            closest_ts, closest_fname, closest_ext = closest
            time_diff_ns = abs(main_ts - closest_ts)
            time_diff_ms = time_diff_ns / 1_000_000.0 # 计算毫秒偏差，方便查看
            
            if time_diff_ns <= THRESHOLD_NS:
                frame_mapping[sensor] = (closest_fname, closest_ext)
                current_frame_report.append(f"   [ {sensor} ] 匹配文件: {closest_fname} (偏差: {time_diff_ms:.2f} ms)")
            else:
                is_valid_frame = False
                break
        
        if is_valid_frame:
            aligned_frames.append((main_ts, frame_mapping))
            report_lines.extend(current_frame_report)

    # 写入报告
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print("\n" + "-" * 60)
    print(f"✅ 对齐逻辑计算完成。")
    print(f"📊 成功匹配帧数: {len(aligned_frames)} 帧")
    print(f"🗑️ 因超出 {THRESHOLD_MS}ms 阈值丢弃: {len(main_data) - len(aligned_frames)} 帧")
    print(f"📝 详细对齐日志已保存至: ./{REPORT_FILE}")
    print("-" * 60)

    # ================== 第二阶段：交互确认与执行 ==================
    if not aligned_frames:
        print("⚠️ 未找到任何匹配数据，程序结束。")
        return

    print("\n请打开并检查当前目录下的 alignment_report.txt 文件。")
    print("确认逻辑无误后，是否将文件提取、重命名（截取 10 位秒级时间戳）并复制到目标文件夹？")
    
    while True:
        choice = input("👉 输入 'y' 执行复制，输入 'n' 放弃退出 (y/n): ").strip().lower()
        if choice == 'y':
            break
        elif choice == 'n':
            print("已取消复制操作，程序安全退出。")
            return

    # 执行复制和重命名
    print(f"\n📂 开始创建目标文件夹并复制数据: {TARGET_DIR}")
    for sensor in SENSOR_DIRS:
        os.makedirs(os.path.join(TARGET_DIR, sensor), exist_ok=True)
        
    for idx, (unified_ts, mapping) in enumerate(aligned_frames):
        # 核心修改：将 19 位时间戳转为字符串后，截取前 10 位（秒级）
        sec_level_name = str(unified_ts)[:10] 
        
        for sensor, (old_fname, ext) in mapping.items():
            src_path = os.path.join(BASE_DIR, sensor, old_fname)
            dst_path = os.path.join(TARGET_DIR, sensor, f"{sec_level_name}{ext}")
            
            try:
                shutil.copy2(src_path, dst_path)
            except Exception as e:
                print(f"❌ 复制出错: {src_path} -> {dst_path} | 错误: {e}")
        
        if (idx + 1) % 10 == 0 or (idx + 1) == len(aligned_frames):
            print(f"  已处理 {idx + 1} / {len(aligned_frames)} 帧...")

    print("\n🎉 任务完成！所有文件已对齐，并使用 10 位秒级时间戳重新命名。")

if __name__ == "__main__":
    main()