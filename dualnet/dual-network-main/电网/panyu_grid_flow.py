
#panyu_grid_flow.py
#动态读取负荷以及潮流验证

import pandas as pd
import pandapower as pp
import numpy as np

# --- 1 & 2. 加载数据 ---
print("--- 1&2. 正在加载拓扑及负荷数据 ---")
try:
    bus_df = pd.read_csv(r"IEEE123base\bus_data.csv")
    line_df = pd.read_csv(r"IEEE123base\line_data.csv")
    breaker_df = pd.read_csv(r"IEEE123base\breaker.csv")
    breaker_df.columns = [col.strip() for col in breaker_df.columns]
    if 'Status' in breaker_df.columns:
        breaker_df['Status'] = breaker_df['Status'].str.strip().str.strip("'").str.lower()
    
    hourly_loads_df = pd.read_csv(
        r'generated_loads_district_level.csv',
        index_col=0,
        parse_dates=True
    )[lambda df: df.index.minute == 0].copy()
    print("所有数据文件加载成功。")
except FileNotFoundError as e:
    print(f"错误：找不到所需文件 - {e}。")
    exit()


print("--- 全区总负荷水平统计 ---")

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

# --- 3. 构建与区域负荷匹配的110kV电网模型 ---
print("\n--- 3. 正在构建110kV区域等效电网 ---")
net = pp.create_empty_network(name="Panyu 110kV Equivalent Grid")
net.bus['original_bus_no'] = None
bus_map = {}
for _, bus_row in bus_df.iterrows():
    bus_id = bus_row['Bus_No']
    pp_idx = pp.create_bus(net, vn_kv=110.0, name=f"Bus {bus_id}")
    net.bus.at[pp_idx, 'original_bus_no'] = bus_id
    bus_map[bus_id] = pp_idx

# 创建一个220/110kV, 3000MVA的主变压器
source_bus_hv_id, dist_bus_lv_id = 149, 150
if source_bus_hv_id in bus_map and dist_bus_lv_id in bus_map:
    hv_bus_idx = bus_map[source_bus_hv_id]
    net.bus.loc[hv_bus_idx, 'vn_kv'] = 220.0
    pp.create_ext_grid(net, bus=hv_bus_idx, vm_pu=1.0)
    pp.create_transformer_from_parameters(net, hv_bus=hv_bus_idx, lv_bus=bus_map[dist_bus_lv_id], sn_mva=3000, vn_hv_kv=220.0, vn_lv_kv=110.0, vk_percent=12.5, vkr_percent=0.4, pfe_kw=100, i0_percent=0.5)

# 使用典型的110kV线路参数创建常规线路
def create_lines_from_df(net, df, bus_map, is_breaker=False, line_params=None):
    if line_params is None: 
        line_params = {"r_ohm_per_km": 0.08, "x_ohm_per_km": 0.35, "c_nf_per_km": 10.0, "max_i_ka": 1.5}
    ft_to_km = 0.0003048
    for _, row in df.iterrows():
        from_bus_no, to_bus_no = row.get('From'), row.get('To')
        length_ft = 10 if is_breaker else row.get('Length_ft', 0)
        from_bus_idx, to_bus_idx = bus_map.get(from_bus_no), bus_map.get(to_bus_no)
        if from_bus_idx is not None and to_bus_idx is not None:
            pp.create_line_from_parameters(net, from_bus=from_bus_idx, to_bus=to_bus_idx, length_km=length_ft * ft_to_km, **line_params, name=f"Line {from_bus_no}-{to_bus_no}")

create_lines_from_df(net, line_df, bus_map)
closed_breakers_df = breaker_df[breaker_df['Status'] == 'closed']
create_lines_from_df(net, closed_breakers_df, bus_map, is_breaker=True)
buses_to_drop_indices = [bus_map[b] for b in [124, 126, 451, 350, 251] if b in bus_map]
if buses_to_drop_indices:
    pp.drop_buses(net, buses=buses_to_drop_indices)

# *** 核心修改：3a. 使用正确的函数 create_line_from_parameters 来增加联络线 ***
print("--- 3a. 正在增加联络线以加固电网结构 ---")
tie_lines_to_add = [
    (54, 94),
    (18, 160),
    (57, 67)
]
# 为联络线定义一个低阻抗、高容量的110kV线路类型参数
tie_line_params = {
    "r_ohm_per_km": 0.06,
    "x_ohm_per_km": 0.3,
    "c_nf_per_km": 11.0,
    "max_i_ka": 2.0
}
for from_b, to_b in tie_lines_to_add:
    if from_b in bus_map and to_b in bus_map:
        pp.create_line_from_parameters(net, 
                                     from_bus=bus_map[from_b], 
                                     to_bus=bus_map[to_b], 
                                     length_km=5, # 假设联络线长度为5km
                                     r_ohm_per_km=tie_line_params["r_ohm_per_km"],
                                     x_ohm_per_km=tie_line_params["x_ohm_per_km"],
                                     c_nf_per_km=tie_line_params["c_nf_per_km"],
                                     max_i_ka=tie_line_params["max_i_ka"],
                                     name=f"Tie Line {from_b}-{to_b}")
        print(f"已增加联络线: {from_b} <--> {to_b}")
print("电网骨架构建完成。")


# --- 4. 初始化负荷与无功补偿 ---
print("\n--- 4. 正在初始化负荷与无功补偿 ---")
POWER_FACTOR = 0.95
q_per_p_ratio = np.tan(np.arccos(POWER_FACTOR))
column_to_load_idx = {}
for col_name in hourly_loads_df.columns:
    bus_id = int(col_name.split('_')[1])
    if bus_id in bus_map:
        bus_idx = bus_map[bus_id]
        load_idx = pp.create_load(net, bus=bus_idx, p_mw=0, q_mvar=0, name=f"Load on Bus {bus_id}")
        column_to_load_idx[col_name] = load_idx
industrial_nodes = [42, 60, 41, 12, 1, 98, 20, 24, 76]
commercial_nodes = [34, 46, 62, 5, 83, 77, 85, 33, 90, 80, 68, 88, 71, 109, 84, 19, 96, 64]
compensation_nodes = industrial_nodes + commercial_nodes
for bus_id in compensation_nodes:
    if bus_id in bus_map:
        pp.create_shunt(net, bus=bus_map[bus_id], p_mw=0, q_mvar=-50.0)
print("所有负荷元件和无功补偿已在网络中创建完毕。")

# --- 5. 开始时序仿真循环 ---
print("\n--- 5. 开始进行小时级时序潮流计算 ---")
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