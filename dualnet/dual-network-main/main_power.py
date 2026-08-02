import sys
import os
import pandas as pd
import pandapower as pp
import numpy as np

# ==========================================
# 1. 环境配置 (解决路径问题)
# ==========================================
def setup_env():
    """
    配置运行环境，将电网子模块路径加入 sys.path，
    确保可以导入 utils 下的工具函数。
    """
    # 获取当前文件 (main_power.py) 所在的绝对路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 定义电网代码核心目录: 双网融合/电网/panyu_power-master
    power_core_path = os.path.join(current_dir, '电网')
    
    # 将该路径加入 Python 搜索路径
    if power_core_path not in sys.path:
        sys.path.append(power_core_path)
        print(f"[环境配置] 已添加电网模块路径: {power_core_path}")
    
    return current_dir, power_core_path

# 先执行环境配置
root_dir, power_core_path = setup_env()

# ==========================================
# 2. 导入电网工具函数
# ==========================================
try:
    # 这些文件都在 utils/ 下
    from utils.gen_utils import create_gens_from_csv, create_ext, draw_gen
    from utils.bus_utils import creat_buses_from_csv
    from utils.line_utis import create_lines_from_csv
    from utils.load_utils import create_loads_from_csv
    from utils.shunt_utils import creat_shunts_from_csv
    from utils.net_utils import calculate_pf # 如果有用到
    print("[模块导入] 成功导入电网工具函数。")
except ImportError as e:
    print(f"!!! [错误] 无法导入工具模块: {e}")
    print("请检查 '电网/utils' 目录是否存在。")
    sys.exit(1)

# ==========================================
# 3. 主逻辑
# ==========================================
def main():
    print("\n========================================")
    print("      电网时序仿真与线路过载检查      ")
    print("========================================")

    # 定义数据文件夹路径 (绝对路径)
    data_dir = os.path.join(power_core_path, 'panyu_data')
    
    # --- A. 创建电网模型 ---
    print("\n>>> [1/5] 正在构建电网模型...")
    try:
        net = pp.create_empty_network(name="Panyu 110kV Equivalent Grid")
        
        # 使用 os.path.join 拼接完整路径，确保能在任何目录下运行
        bus_map = creat_buses_from_csv(net, os.path.join(data_dir, "buses.csv"))
        create_lines_from_csv(net, os.path.join(data_dir, "line.csv"))
        create_loads_from_csv(net, os.path.join(data_dir, "loads.csv"), bus_map)
        create_gens_from_csv(net, os.path.join(data_dir, "gens.csv"))
        create_ext(net, source_bus_hv_id=150, dist_bus_lv_id=149, bus_map=bus_map)
        creat_shunts_from_csv(net, os.path.join(data_dir, "shunts.csv"))
        
        print("    电网模型构建完成。")

    except FileNotFoundError as e:
        print(f"!!! [错误] 找不到数据文件: {e}")
        return
    except Exception as e:
        print(f"!!! [错误] 构建电网时发生异常: {e}")
        return

    # --- B. 加载时序负荷数据 ---
    print("\n>>> [2/5] 加载时序负荷数据...")
    ts_file_path = os.path.join(data_dir, 'generated_loads_district_level_new.csv')
    
    if not os.path.exists(ts_file_path):
        print(f"!!! [错误] 找不到时序负荷文件: {ts_file_path}")
        return

    # 读取 CSV 并解析时间索引
    hourly_loads_df = pd.read_csv(
        ts_file_path,
        index_col=0,
        parse_dates=True
    )[lambda df: df.index.minute == 0].copy() # 仅筛选整点数据

    total_steps = len(hourly_loads_df)
    print(f"    成功加载 {total_steps} 个时间点的数据。")

    # --- C. 准备仿真参数 ---
    print("\n>>> [3/5] 准备仿真参数...")
    POWER_FACTOR = 0.95
    q_per_p_ratio = np.tan(np.arccos(POWER_FACTOR))
    
    # 预先计算 P 和 Q 的矩阵，加速循环
    p_mw_values = hourly_loads_df.values
    q_mvar_values = p_mw_values * q_per_p_ratio
    
    init_strategy = 'flat'
    
    # 统计变量
    overload_records = []
    success_count = 0
    failure_count = 0

    # --- D. 循环仿真 ---
    print("\n>>> [4/5] 开始执行时序潮流计算...")
    print("    (仅记录线路负载率 > 100% 的严重过载情况)")

    for i, timestamp in enumerate(hourly_loads_df.index):
        # 每 100 步打印一次进度
        if (i + 1) % 100 == 0 or i == 0:
            print(f"    -> 正在计算: {timestamp} ({i+1}/{total_steps})")

        # 1. 更新负荷
        net.load.p_mw = p_mw_values[i]
        net.load.q_mvar = q_mvar_values[i]

        # 2. 运行潮流计算
        try:
            pp.runpp(net, algorithm='nr', init=init_strategy, max_iteration=40, tolerance_mva=1e-5)
            
            # 计算成功
            success_count += 1
            init_strategy = 'results' # 使用本次结果作为下次计算的起点
            
            # 3. 检查过载 (Loading > 100%)
            # net.res_line 是潮流计算后自动生成的结果表
            overloaded_mask = net.res_line.loading_percent > 100.0
            
            if overloaded_mask.any():
                overloaded_lines = net.res_line[overloaded_mask]
                
                for line_idx, row in overloaded_lines.iterrows():
                    # 尝试获取线路名称
                    line_name = f"Line {line_idx}"
                    if 'name' in net.line.columns:
                         line_name = net.line.at[line_idx, 'name']
                    
                    # 记录数据
                    overload_records.append({
                        'timestamp': timestamp,
                        'line_id': line_idx,
                        'line_name': line_name,
                        'loading_percent': row['loading_percent'],
                        'current_ka': row['i_ka'],
                        'limit_ka': net.line.at[line_idx, 'max_i_ka']
                    })

        except pp.LoadflowNotConverged:
            failure_count += 1
            init_strategy = 'flat' # 不收敛则重置
        except Exception as e:
            failure_count += 1
            init_strategy = 'flat'
            # 可以在这里打印错误，为了保持控制台整洁暂略

    # --- E. 输出报告 ---
    print("\n>>> [5/5] 仿真结束。生成报告...")
    print("="*50)
    
    # 1. 收敛性报告
    print(f"总时间步数: {total_steps}")
    print(f"成功收敛:   {success_count}")
    print(f"计算失败:   {failure_count}")
    if total_steps > 0:
        print(f"收敛率:     {success_count/total_steps*100:.2f}%")
    
    # 2. 过载报告
    print("-" * 30)
    if not overload_records:
        print("✅ 结果：电网运行安全，全程无线路过载。")
    else:
        print(f"⚠️ 警告：共发现 {len(overload_records)} 次线路过载事件！")
        
        df_records = pd.DataFrame(overload_records)
        
        # 统计最严重的时刻
        print("\n[Top 5] 过载最频繁的时间点:")
        print(df_records['timestamp'].value_counts().head(5))
        
        # 统计最脆弱的线路
        print("\n[Top 5] 过载最频繁的线路:")
        print(df_records['line_name'].value_counts().head(5))
        
        # 统计最高负载率
        print("\n[Top 5] 最高负载率记录:")
        top_loads = df_records.sort_values('loading_percent', ascending=False).head(5)
        for _, row in top_loads.iterrows():
            print(f"  - {row['timestamp']} | {row['line_name']} | "
                  f"负载率: {row['loading_percent']:.2f}% | "
                  f"电流: {row['current_ka']:.3f}/{row['limit_ka']:.3f} kA")
        
        # 保存详细结果到文件
        out_file = "overload_report.csv"
        df_records.to_csv(out_file, index=False)
        print(f"\n详细过载记录已保存至: {os.path.abspath(out_file)}")

    print("="*50)

if __name__ == "__main__":
    main()