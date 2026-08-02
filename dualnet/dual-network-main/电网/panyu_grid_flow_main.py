
#panyu_grid_flow.py
#动态读取负荷以及潮流验证

import pandas as pd
import pandapower as pp
import numpy as np
from utils.gen_utils import *
from utils.bus_utils import *
from utils.line_utis import *
from utils.load_utils import *
from utils.shunt_utils import *
from utils.net_utils import *
# --- 1 & 2. 加载数据 ---
print("--- 1. 创建电网 ---")
try:
    net = pp.create_empty_network(name="Panyu 110kV Equivalent Grid") # 创建电网
    bus_map = {} # 创建一个空的字典，用于bus_id和bus_pp_id之间的映射关系,键是bus_id,值是bus_pp_id
    print("--- 正在创建bus节点 ---")
    bus_map = creat_buses_from_csv(net, r"panyu_data/buses.csv")
    print("--- 正在创建line ---")
    create_lines_from_csv(net,r"panyu_data/line.csv")
    # draw_bus(net, add_vm=False)
    # 看看拓扑是否正确
    print("--- 正在创建负载 ---")
    create_loads_from_csv(net,r'panyu_data/loads.csv',bus_map)
    print("--- 创建发电机 ---")
    create_gens_from_csv(net,r'panyu_data/gens.csv')
    # 由与外部电网一般一整个电网就一个外部电网，所以没有写成从csv文件读取创建的形式，直接写成了用函数创建的形式放在gen_utils.py中
    print("--- 创建外部电网 ---")
    create_ext(net,source_bus_hv_id=150,dist_bus_lv_id=149,bus_map=bus_map)
    print("--- 创建电容 ---")
    creat_shunts_from_csv(net, r'panyu_data/shunts.csv')
    draw_gen(net,"./res/panyu_grid_gen_visualization.html",vm_label=False)
    pp.diagnostic(net)

except FileNotFoundError as e:
    print(f"错误：找不到所需文件 - {e}。")
    exit()


print("--- 2. 全区总负荷水平统计 ---")
hourly_loads_df = pd.read_csv(
        r'.\panyu_data\generated_loads_district_level_new.csv',
        index_col=0,
        parse_dates=True
    )[lambda df: df.index.minute == 0].copy()
total_load_series = hourly_loads_df.sum(axis=1)

load_stats = total_load_series.describe()

print("根据生成的时序数据，系统总有功功率 (MW) 的统计情况如下：\n")
print(f"  - 平均负荷 (mean):  {load_stats['mean']:.2f} MW")
print(f"  - 最小负荷 (min):   {load_stats['min']:.2f} MW  (出现在: {total_load_series.idxmin()})")
print(f"  - 最大负荷 (max):   {load_stats['max']:.2f} MW  (出现在: {total_load_series.idxmax()})")
print(f"  - 标准差 (std):    {load_stats['std']:.2f} MW")

print("\n分布情况:")
print(f"  - 25% 的时间负荷低于: {load_stats['25%']:.2f} MW")
print(f"  - 50% 的时间负荷低于 (中位数): {load_stats['50%']:.2f} MW")
print(f"  - 75% 的时间负荷低于: {load_stats['75%']:.2f} MW")
print("="*50)


# --- 5. 开始时序仿真循环 ---
print("\n--- 5. 开始进行小时级时序潮流计算 ---")
POWER_FACTOR = 0.95
q_per_p_ratio = np.tan(np.arccos(POWER_FACTOR))
success_count, failure_count = 0, 0
failed_timestamps = []
p_mw_values = hourly_loads_df.values
q_mvar_values = p_mw_values * q_per_p_ratio
init_strategy = 'flat'
total_steps = len(hourly_loads_df)

for i, timestamp in enumerate(hourly_loads_df.index):
    if (i + 1) % 100 == 0 or i == 0:
        print(f"--- 正在仿真: {timestamp} (第 {i+1}/{total_steps} 步) ---")
    net.load.p_mw = p_mw_values[i]
    net.load.q_mvar = q_mvar_values[i]
    try:
        pp.runpp(net, algorithm='nr', init=init_strategy, max_iteration=40, tolerance_mva=1e-5)
        success_count += 1
        init_strategy = 'results'
        #print(f"潮流收敛在{timestamp}")
    except Exception as e:
        failure_count += 1
        failed_timestamps.append(timestamp)
        init_strategy = 'flat'
        #print(f"潮流不收敛在{timestamp}")

# --- 6. 统计并打印收敛情况 ---
print("\n--- 时序潮流仿真全部完成 ---")
if total_steps > 0:
    convergence_ratio = (success_count / total_steps) * 100
    print(f"\n{'='*50}\n--- 收敛情况统计 ---\n"
          f"总计仿真步数: {total_steps} (小时级)\n"
          f"成功收敛步数: {success_count}\n"
          f"失败收敛步数: {failure_count}\n"
          f"整体完全收敛比例: {convergence_ratio:.2f}%\n{'='*50}")
    if failure_count > 0:
        print("\n发生失败的时间戳 (最多显示前10个):")
        for ts in failed_timestamps[:10]:
            print(ts)