#panyu_grid.py
# 测试
#静态的电网建模以及可视化
import pandas as pd
import pandapower as pp
import folium
import numpy as np
import pandapower.toolbox as tb
from utils.gen_utils import *
from utils.bus_utils import *
from utils.line_utis import *
from utils.load_utils import *
from utils.shunt_utils import *
# 1. 加载所有需要的拓扑和负荷数据
print("--- 1. 正在加载拓扑及负荷数据 ---")
try:
    bus_df = pd.read_csv(r"IEEE123base\bus_data.csv")
    line_df = pd.read_csv(r"IEEE123base\line_data.csv")
    breaker_df = pd.read_csv(r"IEEE123base\breaker.csv")
    breaker_df.columns = [col.strip() for col in breaker_df.columns]
    if 'Status' in breaker_df.columns:
        breaker_df['Status'] = breaker_df['Status'].str.strip().str.strip("'").str.lower()

    print("所有数据文件加载成功。")

except FileNotFoundError as e:
    print(f"错误：找不到所需文件 - {e}。")
    exit()

# 2. 定义固定的节点类型分类
residential_nodes = [75, 43, 63, 6, 70, 79, 94, 9, 39, 4, 38, 107, 7, 103, 31, 86, 17, 104, 114, 55, 30, 99, 106, 92, 59, 10, 48, 112, 58, 16, 22, 111, 2, 73, 56, 50]
commercial_nodes = [34, 46, 62, 5, 83, 77, 85, 33, 90, 80, 68, 88, 71, 109, 84, 19, 96, 64]
industrial_nodes = [42, 60, 41, 12, 1, 98, 20, 24, 76]
general_nodes = [53, 29, 66, 82, 87, 52, 49, 11, 47, 95, 35, 113, 100, 32, 28, 45, 69, 74, 51, 65, 37, 102]
bus_to_type_map = {bus: 'residential' for bus in residential_nodes}
bus_to_type_map.update({bus: 'commercial' for bus in commercial_nodes})
bus_to_type_map.update({bus: 'industrial' for bus in industrial_nodes})
bus_to_type_map.update({bus: 'general' for bus in general_nodes})

# 3. 坐标平移缩放

def map_value(value, from_min, from_max, to_min, to_max):
    return to_min + (value - from_min) * (to_max - to_min) / (from_max - from_min)

x_min, x_max = bus_df['X_Coord'].min(), bus_df['X_Coord'].max()
y_min, y_max = bus_df['Y_Coord'].min(), bus_df['Y_Coord'].max()
panyu_coords_wgs84 = [113.2525, 22.9145, 113.4984, 23.04]
lon_min, lat_min, lon_max, lat_max = panyu_coords_wgs84

bus_df['lon'] = bus_df['X_Coord'].apply(lambda x: map_value(x, x_min, x_max, lon_min, lon_max))
bus_df['lat'] = bus_df['Y_Coord'].apply(lambda y: map_value(y, y_min, y_max, lat_min, lat_max))

print("坐标映射完成。")
bus_coords_map = bus_df.set_index('Bus_No')[['lat', 'lon']].to_dict('index')

# print(bus_coords_map)
# 4. 构建与区域负荷匹配的110kV电网模型
print("\n--- 4. 正在构建110kV区域等效电网 ---")
net = pp.create_empty_network(name="Panyu 110kV Equivalent Grid")
net.bus['original_bus_no'] = None
bus_map = {}

bus_map = creat_buses_from_csv(net,'./panyu_data/buses.csv')
# 在创建完线路信息后再画出来


# for _, bus_row in bus_df.iterrows():
#
#     bus_id = bus_row['Bus_No']
#     # vn_kv是值总线的额定电压，vn_kv是值总线的额定电压，name是总线的名称，geodata是总线的经纬度坐标。
#     pp_idx = pp.create_bus(net, vn_kv=110.0, name=f"Bus {bus_id}", geodata=(bus_coords_map[bus_id]['lon'], bus_coords_map[bus_id]['lat']),
#                            max_vm_pu=1.05, min_vm_pu=0.95)
#     # .at[] 是 Pandas 中的一种方法，用于 按标签访问或修改 DataFrame 中的 单个元素。
#     # pp_idx是行标签，'original_bus_no'是列标签
#     net.bus.at[pp_idx, 'original_bus_no'] = bus_id  # 添加原本的总线编号
#     bus_map[bus_id] = pp_idx  # 总线索引，方便后续访问和操作
#     node_type = bus_to_type_map.get(bus_id, 'Unknown')
#     net.bus.at[pp_idx, 'type'] = node_type

source_bus_hv_id, dist_bus_lv_id = 150, 149
if source_bus_hv_id in bus_map and dist_bus_lv_id in bus_map:
    hv_bus_idx = bus_map[source_bus_hv_id]
    # net.bus.loc[]用于访问单个元素、行、列或切片，或者多列
    # net.bus.at[]用于访问单个元素
    net.bus.loc[hv_bus_idx, 'vn_kv'] = 220.0
    pp.create_ext_grid(net, bus=hv_bus_idx, vm_pu=1.01,
                       max_p_mw=6000, min_p_mw=0,
                       max_q_mvar=3000, min_q_mvar=-3000)
    # 设置外部电网的价格
    costeg = pp.create_poly_cost(net, 0, 'ext_grid', cp1_eur_per_mw=12)
    pp.create_transformer_from_parameters(net,
                                          hv_bus=hv_bus_idx,
                                          lv_bus=bus_map[dist_bus_lv_id],
                                          sn_mva=6000,
                                          vn_hv_kv=220.0,
                                          vn_lv_kv=110.0,
                                          vk_percent=12.5,
                                          vkr_percent=0.4, pfe_kw=100,
                                          i0_percent=0.5)

# 从DataFrame中批量读取线路信息，并在pandapower中的电网模型中创建线路
def create_lines_from_df(net, df, bus_map, is_breaker=False, line_params=None):
    if line_params is None:
        # r_ohm_per_km	每公里的电阻、x_ohm_per_km	每公里的电抗、c_nf_per_km	每公里的电容
        # max_i_ka	最大电流容量
        line_params = {"r_ohm_per_km": 0.08, "x_ohm_per_km": 0.35, "c_nf_per_km": 10.0, "max_i_ka": 35.0}
    ft_to_km = 0.0003048 # 将长度单位从英尺转换为千米，因为pandapower使用的是国际单位制
    for _, row in df.iterrows():
        from_bus_no, to_bus_no = row.get('From'), row.get('To')
        length_ft = get_dis(net,from_bus_no, to_bus_no, bus_map)
        # 设置线路强度，若是断路器，则长度为10英尺，代表非常短的距离
        length_ft = 10*ft_to_km if is_breaker else length_ft
        from_bus_idx, to_bus_idx = bus_map.get(from_bus_no), bus_map.get(to_bus_no)
        # 起始bus的pandapower索引，目标bus的pandapower索引
        if from_bus_idx is not None and to_bus_idx is not None:
            pp.create_line_from_parameters(net, from_bus=from_bus_idx, to_bus=to_bus_idx,
                                           length_km=length_ft, **line_params,
                                           name=f"Line {from_bus_no}-{to_bus_no}")
create_lines_from_df(net, line_df, bus_map)

# 从断路器数据表中筛选出状态为’closed‘的断路器
closed_breakers_df = breaker_df[breaker_df['Status'] == 'closed']
# 用非常短的“线路”来模拟断路器闭合
create_lines_from_df(net, closed_breakers_df, bus_map, is_breaker=True)

# 在pandapower电网模型中手动添加几条线路
# 增加这些线路是为了增强电网的可靠性、稳定性和可控性
tie_lines_to_add = [(54, 94), (18, 160), (57, 67)] # 这些bus编号不是pandapower的内部索引，而是数据源中的“原始编号”
tie_line_params = {"r_ohm_per_km": 0.06, # 每公里电阻
                   "x_ohm_per_km": 0.3,  # 每公里电抗
                   "c_nf_per_km": 11.0,  # 每公里电容
                   "max_i_ka": 40.0} # 最大电流容量
for from_b, to_b in tie_lines_to_add:
    if from_b in bus_map and to_b in bus_map:
        pp.create_line_from_parameters(net, from_bus=bus_map[from_b], to_bus=bus_map[to_b], length_km=5, **tie_line_params, name=f"Tie Line {from_b}-{to_b}")

# 我要给大学城添加几条线路
university_lines_to_add = [(93,209),(209,208),(208,203),(209,205),(205,218),(208,207),
                           (207,210),(218,212),(210,206),(212,219),(219,211),
                           (209,220),(220,215),(215,216),(216,204),(204,217),
                           (216,214),(214,200),(200,202),(200,213),(213,201),
                           (202,222),(222,221),(89,217),(219,215)]

university_line_params = {"r_ohm_per_km": 0.06,
                          "x_ohm_per_km": 0.3,
                          "c_nf_per_km": 11.0,
                          "max_i_ka": 35.0}
add_line(net,university_lines_to_add,university_line_params,bus_map,raise_on_error=False)

create_loads_from_csv(net,'panyu_data/loads.csv',bus_map)
# 可视化bus和line的信息
#删除大学城节点
# pp.drop_buses(net,[128,129,130,131,132,133,134,135,136,137,138
# ,139,140,141,142,143,144,145,146,147,148,149,150])




# 添加发电机
# add_single_gen(net,92)
# pp.create_gen(net,
#               bus=92,  # 使用 pandapower 内部的 bus 节点编号
#               p_mw=500,
#               # 使用 pandapower 节点的负荷数据 * 0.9,  # 设置为该节点负荷的 90%
#               max_p_mw=700,  # 最大有功功率
#               min_p_mw=0,
#               min_q_mvar=-400,
#               max_q_mvar=400,
#               vm_pu=1.01,
#               controllable=True,
#               name=f"Gen at Bus {int(net.bus.at[137, 'original_bus_no'])}",
#               type="AutoGen")

# delete_buses(net,[128,129,130,131,132,133,134,135,136,137,138
# ,139,140,141,142,143,144,145,146,147,148,149,150],bus_map)
print(net.bus)
# delete_buses(net,[128,129,130,150],bus_map)
# pp.drop_buses(net,[128,129,130,150])
# create_lines_from_csv(net,'panyu_data/line.csv')
# draw_bus(net,False)
# write_line(net)
# print(net.line)
print(net.line)
print("电网骨架构建完成。")

# 5. 初始化负荷与无功补偿 (使用高峰时刻数据)
# 找到系统负荷的高峰时刻（最高总负荷那一小时），并提取当时的各节点负荷数据，以便后续初始化建模或可视化使用。
print("\n--- 5. 正在初始化负荷与无功补偿 ---")
# 符合就是用电设备对电网的消耗，负荷分为有功负荷(产生热、光、机械)和无功负荷(维持电压...的辅助能量)
# 无功补偿，就是在电网中添加无功功率，帮助电压维持稳定
# 无功补偿决定了电压是否能维持在安全范围
# 计算每一小时的“总负荷”
# total_load_per_hour = loads_timeseries_df.sum(axis=1)
# # 函数.idxmax()是返回最大值对应的“索引”位置，而不是值本身。
# peak_load_timestamp = total_load_per_hour.idxmax()
# # 提取高峰负荷时刻那一行的数据
# peak_load_data = loads_timeseries_df.loc[peak_load_timestamp]
# print(f"将使用系统高峰时刻 {peak_load_timestamp} 的负荷数据进行可视化。")
#
# POWER_FACTOR = 0.95 # 功率因数
# # np.arccos(x)是求饭余弦函数的
# # 计算无功功率和有功功率的比例
# # 根据功率因数，计算无功功率Q与有功功率P的比例
# q_per_p_ratio = np.tan(np.arccos(POWER_FACTOR))
# 根据系统高峰负荷数据，将每个bus上的有功负荷与推算的无功负荷添加到Pandapower电网模型中，
# 作为一个负荷节点进行建模
# for col_name, p_mw in peak_load_data.items():
#     bus_id = int(col_name.split('_')[1])
#     if bus_id in bus_map:
#         bus_idx = bus_map[bus_id] # 查出pandapower模型中该bus的索引
#         node_type = bus_to_type_map.get(bus_id, 'Unknown') # 根据该bus的类型，若bus_id不在bus_to_type_map中就返回默认值
#         q_mvar = p_mw * q_per_p_ratio # 根据有功负荷和无功功率因数，计算无功功率Q
#         # 创建负荷
#         # string.capitalize()将字符串的第一个字符大写，并返回修改后的字符串。
#         if node_type == 'residential' or node_type == 'general' or node_type == 'Unknown':
#             pp.create_load(net, bus=bus_idx, p_mw=p_mw, q_mvar=q_mvar,max_p_mw = 1*p_mw,
#                            min_p_mw = 0.8*p_mw,max_q_mvar=1.5*q_mvar,min_q_mvar=0.8*q_mvar,
#                            name=f"{node_type.capitalize()} Load at Bus {bus_id}")
#         elif node_type == 'commercial':
#             pp.create_load(net, bus=bus_idx, p_mw=p_mw, q_mvar=q_mvar,max_p_mw = 1.5*p_mw,
#                            min_p_mw = 0.8*p_mw,max_q_mvar=1.5*q_mvar,min_q_mvar=0.8*q_mvar,
#                            name=f"{node_type.capitalize()} Load at Bus {bus_id}")
#         elif node_type == 'industrial':
#             pp.create_load(net, bus=bus_idx, p_mw=p_mw, q_mvar=q_mvar, max_p_mw=1.5 * p_mw,
#                            min_p_mw=0.8 * p_mw, max_q_mvar=2.5 * q_mvar, min_q_mvar=0.5 * q_mvar,
#                            name=f"{node_type.capitalize()} Load at Bus {bus_id}")


# compensation_nodes = industrial_nodes + commercial_nodes
# 添加电容维持稳定
# for bus_id in compensation_nodes:
#     if bus_id in bus_map:
#         pp.create_shunt(net, bus=bus_map[bus_id], p_mw=0, q_mvar=-50.0)
create_compensation_shunt(net)
print("所有负荷元件和无功补偿已在网络中创建完毕。")

# 从文件中读取出发电机的信息并进行设置
# create_gens_from_csv(net, "./panyu_data/gens.csv")
# 由于距离变了，要重新开始调试，重新创建发电机


add_single_gen(net,54)
add_single_gen(net,17)
add_single_gen(net,48)
add_single_gen(net,59)
add_single_gen(net,75)
add_single_gen(net,77)
add_single_gen(net,80)
add_single_gen(net,67)

add_single_gen(net,12)

add_single_gen(net,137)
add_single_gen(net,144)
add_single_gen(net,146)

# 设置外部电网的电价
# costeg = pp.create_poly_cost(net,0,'ext_grid',cp1_eur_per_mw=10)
costgen54 = pp.create_poly_cost(net,54,'gen',cp1_eur_per_mw=12)
costgen17 = pp.create_poly_cost(net,17,'gen',cp1_eur_per_mw=12)
costgen48 = pp.create_poly_cost(net,48,'gen',cp1_eur_per_mw=12)
costgen59 = pp.create_poly_cost(net,59,'gen',cp1_eur_per_mw=12)
costgen75 = pp.create_poly_cost(net,75,'gen',cp1_eur_per_mw=12)
costgen77 = pp.create_poly_cost(net,77,'gen',cp1_eur_per_mw=12)
costgen80 = pp.create_poly_cost(net,80,'gen',cp1_eur_per_mw=12)
costgen67 = pp.create_poly_cost(net,67,'gen',cp1_eur_per_mw=12)

costgen12 = pp.create_poly_cost(net,12,'gen',cp1_eur_per_mw=12)
costgen137 = pp.create_poly_cost(net,137,'gen',cp1_eur_per_mw=12)
costgen144 = pp.create_poly_cost(net,144,'gen',cp1_eur_per_mw=12)
costgen146 = pp.create_poly_cost(net,146,'gen',cp1_eur_per_mw=12)

# delete_buses(net,[134,138
# ,139,140,147],bus_map)
draw_bus(net,False)
# 6. 清理并运行潮流计算
# buses_to_drop_indices = [bus_map[b] for b in [124, 126, 451, 350, 251] if b in bus_map]
# if buses_to_drop_indices:
#     pp.drop_buses(net, buses=buses_to_drop_indices)

pp.diagnostic(net)
# write_bus(net)
# 进行潮流计算
try:
    print("\n运行潮流计算...")
    pp.runpp(net)
    print("潮流计算成功！")

    # 进行电网健康测试
    from utils.test_grid_health import test_grid_health
    test_results = test_grid_health(net, "番禺电网健康检查")

    if test_results['passed']:
        print("\n 电网运行正常，可以继续可视化")
        print(net.res_line)
        print(net.line)
        print(net.load)
        print(net.gen)
        print(net.bus)
    else:
        print("\n 电网存在问题，请检查参数设置")
        print("主要问题:")
        for error in test_results['errors'][:3]:  # 只显示前3个错误
            print(f"  - {error}")
        print(" 继续执行但结果可能不可靠")

    # 画出充电站的位置
    # draw_gen(net)
except Exception as e:
    print(f"\n潮流计算失败: {e}")

# 进行最优潮流计算
try:
    print("\n进行最优潮流计算...")
    pp.runopp(net,verbose=True,delta=1e-16)
    print("最优潮流计算成功！")

    # 保存PF结果用于对比
    net_pf = net.copy()

    # 测试OPF结果健康状态
    from utils.test_opf_health import test_opf_health, compare_opf_with_pf
    opf_results = test_opf_health(net, net_pf, "番禺电网OPF健康检查")

    if opf_results['passed']:
        print("OPF结果健康检查通过")

        # 对比分析
        compare_results = compare_opf_with_pf(net, net_pf, "番禺电网OPF vs PF对比")

        if compare_results['opf_better']:
            print("OPF成功优化了电网运行")
        else:
            print(" OPF未能明显改善电网运行")

        # 显示结果
        print(f"res_gen:{net.res_gen}")
        print(f"res_ext_gen:{net.res_ext_grid}")
        print(f"res_cost:{net.res_cost}")

        # 潮流计算没问题，更新所有csv文件里的数据
        write_gen(net)
        write_bus(net)
        write_line(net)
        write_shunt(net)

        # 可视化
        print("\n正在使用 Folium 生成交互式地图...")
        map_center = [bus_df['lat'].mean(), bus_df['lon'].mean()]
        m = folium.Map(location=map_center, zoom_start=11, tiles='OpenStreetMap')
        line_group = folium.FeatureGroup(name='线路 (Lines)').add_to(m)
        type_colors = {
            'residential': ('blue', folium.FeatureGroup(name='居民区负荷节点').add_to(m)),
            'commercial': ('green', folium.FeatureGroup(name='商业区负荷节点').add_to(m)),
            'industrial': ('red', folium.FeatureGroup(name='工业区负荷节点').add_to(m)),
            'general': ('purple', folium.FeatureGroup(name='综合负荷节点').add_to(m)),
            'Unknown': ('gray', folium.FeatureGroup(name='其他母线').add_to(m))
        }
        for index, bus_data in net.bus.iterrows():
            bus_id = int(bus_data['original_bus_no'])
            node_type = bus_to_type_map.get(bus_id, 'Unknown')
            if bus_id in bus_coords_map:
                coords = bus_coords_map[bus_id]
                color, group = type_colors[node_type]

                vm_part = ""
                try:
                    p_mw = net.res_bus.at[bus_id, 'p_mw']
                    q_mvar = net.res_bus.at[bus_id, 'q_mvar']
                    vm_part = f"<br><b>p_mw:</b> {p_mw:.3f} <b>q_mvar:</b> {q_mvar:.2f}"
                except Exception:
                    vm_part = ""
                popup_html = (
                    f"<b>bus_pp_id:</b> {index}"
                    f"<br><b>bus_origin_id:</b> {bus_id}"
                    f"<br><b>Type:</b> {node_type.capitalize()}"
                    f"{vm_part}"
                )
                folium.CircleMarker(
                    location=[coords['lat'], coords['lon']], radius=4, color=color, fill=True, fill_color=color, fill_opacity=0.7,
                    popup=popup_html
                ).add_to(group)
        for _, line_row in net.line.iterrows():
            from_bus_id = int(net.bus.at[line_row['from_bus'], 'original_bus_no'])
            to_bus_id = int(net.bus.at[line_row['to_bus'], 'original_bus_no'])
            if from_bus_id in bus_coords_map and to_bus_id in bus_coords_map:
                from_coords, to_coords = bus_coords_map[from_bus_id], bus_coords_map[to_bus_id]
                folium.PolyLine(
                    locations=[(from_coords['lat'], from_coords['lon']), (to_coords['lat'], to_coords['lon'])],
                    color="gray", weight=1.5, opacity=0.8
                ).add_to(line_group)
        folium.LayerControl().add_to(m)
        output_filename = "panyu_grid_opf_visualization.html"
        m.save(output_filename)
        print(f"OPF结果地图可视化成功！请在浏览器中打开文件: {output_filename}")

    else:
        print("\nOPF结果存在问题:")
        for error in opf_results['errors'][:3]:
            print(f"  - {error}")
        print("跳过结果更新和可视化")

except Exception as e:
    print(f"\n最优潮流计算失败: {e}")


# 7. 使用 Folium进行地图可视化
print("\n正在使用 Folium 生成交互式地图...")
map_center = [bus_df['lat'].mean(), bus_df['lon'].mean()]
# print(f"纬度平均值{bus_df['lat'].mean()}")
# print(f"经度平均值{bus_df['lon'].mean()}")
m = folium.Map(location=map_center, zoom_start=11, tiles='OpenStreetMap')
line_group = folium.FeatureGroup(name='线路 (Lines)').add_to(m)
type_colors = {
    'residential': ('blue', folium.FeatureGroup(name='居民区负荷节点').add_to(m)),
    'commercial': ('green', folium.FeatureGroup(name='商业区负荷节点').add_to(m)),
    'industrial': ('red', folium.FeatureGroup(name='工业区负荷节点').add_to(m)),
    'general': ('purple', folium.FeatureGroup(name='综合负荷节点').add_to(m)),
    'Unknown': ('gray', folium.FeatureGroup(name='其他母线').add_to(m))
}
for index, bus_data in net.bus.iterrows():
    bus_id = int(bus_data['original_bus_no'])
    node_type = bus_to_type_map.get(bus_id, 'Unknown')
    if bus_id in bus_coords_map:
        coords = bus_coords_map[bus_id]
        color, group = type_colors[node_type]

        vm_part = ""
        try:
            p_mw = net.res_bus.at[bus_id, 'p_mw']
            q_mvar = net.res_bus.at[bus_id, 'q_mvar']
            vm_part = f"<br><b>p_mw:</b> {p_mw:.3f} <b>q_mvar:</b> {q_mvar:.2f}"
        except Exception:
            vm_part = ""
        popup_html = (
            f"<b>bus_pp_id:</b> {index}"
            f"<br><b>bus_origin_id:</b> {bus_id}"
            f"<br><b>Type:</b> {node_type.capitalize()}"
            f"{vm_part}"
        )
        folium.CircleMarker(
            location=[coords['lat'], coords['lon']], radius=4, color=color, fill=True, fill_color=color, fill_opacity=0.7,
            popup=popup_html
        ).add_to(group)
for _, line_row in net.line.iterrows():
    from_bus_id = int(net.bus.at[line_row['from_bus'], 'original_bus_no'])
    to_bus_id = int(net.bus.at[line_row['to_bus'], 'original_bus_no'])
    if from_bus_id in bus_coords_map and to_bus_id in bus_coords_map:
        from_coords, to_coords = bus_coords_map[from_bus_id], bus_coords_map[to_bus_id]
        folium.PolyLine(
            locations=[(from_coords['lat'], from_coords['lon']), (to_coords['lat'], to_coords['lon'])],
            color="gray", weight=1.5, opacity=0.8
        ).add_to(line_group)
folium.LayerControl().add_to(m)
output_filename = "panyu_grid_visualization.html"
m.save(output_filename)
print(f"地图可视化成功！请在浏览器中打开文件: {output_filename}")