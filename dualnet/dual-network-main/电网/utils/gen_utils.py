import pandas as pd
import pandapower as pp
import folium
import numpy as np
import pandapower.toolbox as tb
import json
# 选出某个区域中负荷最大的几个节点
'''
net:传入pandapower网络
nodes:传入类型节点，如果是industrial类型的就传入该类型的节点
bus_map:节点映射字典，用于实际节点id和pandapower节点id之间的映射
n=5:默认是取出功率最大的5个节点
'''
def get_largest_load_nodes(net,nodes,bus_map, n=5):
    """
    获取指定节点列表中负荷最大的n个节点。
    参数：
    nodes: 节点列表，每个节点是一个元组，包含节点编号和节点的负荷值。
    n: 要返回的节点数量。
    返回：
    一个包含前n个节点的列表。
    """
    buses = [b for b in nodes if b in bus_map]
    loads = []
    for load in net.load.itertuples():
        oringinal_bus = int(net.bus.at[load.bus,'original_bus_no'])
        if oringinal_bus in buses:
            loads.append((oringinal_bus, load.p_mw))
    sorted_nodes = sorted(loads, key=lambda x: -x[1])
    return sorted_nodes[:n]

# 得到未知节点的列表
# dataframe中的.itertuples()会将DataFrame中的每一行转换为一个命名元组，然后逐行遍历，
'''
net:传入的pandapower网络
bus_to_type_map:这个是将bus节点映射到区域类型的字典
'''
def get_unknow_node(net,bus_to_type_map):
    unknown_nodes = []
    for pp_idx, bus_data in net.bus.iterrows():
        bus_id = bus_data['original_bus_no']
        if bus_to_type_map.get(bus_id,'Unknown')=='Unknown':
            unknown_nodes.append(bus_id)
    return unknown_nodes


'''
添加发电机
'''
def add_gen(net, gen_nodes, bus_map, zone_node, p_threshold=60):
    # 添加某个区域的发电机节点
    buses = [b for b in zone_node if b in bus_map]
    for load in net.load.itertuples():
        original_bus = int(net.bus.at[load.bus, 'original_bus_no'])
        if original_bus in buses and load.p_mw > p_threshold:
            if original_bus in gen_nodes:
                continue  # 防止重复添加
            gen_nodes.append(original_bus)
            pp.create_gen(net,
                          bus=load.bus,  # Pandapower内部索引
                          p_mw=load.p_mw * 0.9,  # 设置为该节点负荷的 90%
                          max_p_mw = load.p_mw * 0.9,
                          min_p_mw = 0,
                          vm_pu=1.03,
                          name=f"Gen at Bus {original_bus}",
                          type="AutoGen")

def add_gen_maxn(net, bus_map, zone_node,n=2):
    # 获取该区域中所有节点的负荷，筛选出所有负载节点（不考虑功率阈值）
    buses = [b for b in zone_node if b in bus_map]
    load_data = []

    gen_nodes = []
    # 遍历所有负载，获取每个负载节点的原始节点编号和功率
    for load in net.load.itertuples():
        original_bus = int(net.bus.at[load.bus, 'original_bus_no'])
        if original_bus in buses:
            load_data.append((load.bus, load.p_mw))  # 保存 pandapower bus 和对应的有功功率

    # 按照有功功率降序排序，选择功率最高的 n 个节点
    load_data_sorted = sorted(load_data, key=lambda x: x[1], reverse=True)[:n]

    # 为功率最高的 n 个节点添加发电机
    for bus_id, p_mw in load_data_sorted:
        if bus_id in gen_nodes:
            continue  # 防止重复添加
        gen_nodes.append(bus_id)

        # 添加发电机
        pp.create_gen(net,
                      bus=bus_id,  # 使用 pandapower 内部的 bus 节点编号
                      p_mw=p_mw * 0.9,  # 设置为该节点负荷的 90%
                      max_p_mw=load.p_mw * 1.2,  # 最大有功功率
                      min_p_mw=0,
                      min_q_mvar = -0.5 * p_mw,
                      max_q_mvar = 0.5 * p_mw,
                      vm_pu=1.01,
                      controllable=True,
                      name=f"Gen at Bus {int(net.bus.at[bus_id, 'original_bus_no'])}",
                      type="AutoGen")
    # 返回的发电机节点是bus_pp_id,而不是origin_bus_id
    return gen_nodes

def add_single_gen(net,bus_pp_id):
    p_mw = net.load.loc[net.load.bus == bus_pp_id, "p_mw"] * 0.9
    max_p_mw = net.load.loc[net.load.bus == bus_pp_id, "p_mw"] * 1.2
    min_q_mvar = -0.5 * net.load.loc[net.load.bus == bus_pp_id, "p_mw"]
    max_q_mvar = 0.5 * net.load.loc[net.load.bus == bus_pp_id, "p_mw"]
    pp.create_gen(net,
                  bus=bus_pp_id,  # 使用 pandapower 内部的 bus 节点编号
                  p_mw=net.load.loc[net.load.bus == bus_pp_id, "p_mw"] * 5,  # 提高发电容量为负荷的5倍
                  max_p_mw=net.load.loc[net.load.bus == bus_pp_id, "p_mw"] * 6,  # 最大有功功率为负荷的6倍
                  min_p_mw=0,
                  min_q_mvar=-2 * net.load.loc[net.load.bus == bus_pp_id, "p_mw"],
                  max_q_mvar=2 * net.load.loc[net.load.bus == bus_pp_id, "p_mw"],
                  vm_pu=1.01,
                  controllable=True,
                  name=f"Gen at Bus {int(net.bus.at[bus_pp_id, 'original_bus_no'])}",
                  type="AutoGen")

"""
删除某个节点的所有发电机
"""
def drop_gen(net,bus_pp_id):
    gen_idx = net.gen.index[net.gen.bus == bus_pp_id]
    if len(gen_idx):
        tb.drop_elements(net,"gen",gen_idx)


def get_geo_data(geo_str):
    '''
    解析geo字符串的函数
    :return: lat--纬度，lng--经度
    '''
    geo_data = json.loads(geo_str)
    lat = geo_data['coordinates'][1]  # 获取纬度
    lng = geo_data['coordinates'][0]  # 获取经度
    return lat,lng

"""
    根据 pandapower 网络中的发电设备绘图，高亮含发电设备的母线。
    - include_sgen: 是否把 sgen 也当作发电点高亮
    - include_ext_grid: 是否把 ext_grid 也当作发电点高亮
    - vm_label: popup 中是否显示电压设定/结果等
"""
def draw_gen(net,output_filename,include_ext_grid=True,vm_label=True):
    print("\n正在使用 Folium 生成交互式地图...")

    # 1.收集含发电设备的bus集合
    # 如果net.gen里有数据，就把发电机所在bus的唯一编号取出来变成集合
    # 如果net.gen是空表，就直接返回一个空集合
    gen_buses = set(net.gen.bus.unique() if len(net.gen) else set())
    if include_ext_grid and len(net.ext_grid):
        gen_buses |= set(net.ext_grid.bus.unique())

    # 计算电网中所有母线节点的地理中心位置，然后将这个位置作为地图的中心点
    map_center = [22.9742681072346,113.383156863901991]
    # 使用Folium创建一个交互式地图，并设置地图的中心位置、缩放级别以及底图类型
    # tiles色湖之底图的类型，OpenStreetMap 是一个开源地图数据源
    m = folium.Map(location=map_center, zoom_start=11, tiles='OpenStreetMap')
    # 创建一个线路图层添加到交互式地图m上
    line_group = folium.FeatureGroup(name='线路 (Lines)').add_to(m)
    # folium.FeatureGroup是指创建一个FeatureGroup，表示这一类型的节点组，并将其添加到地图m上
    type_colors = {
        'residential': ('blue', folium.FeatureGroup(name='居民区负荷节点').add_to(m)),
        'commercial': ('green', folium.FeatureGroup(name='商业区负荷节点').add_to(m)),
        'industrial': ('red', folium.FeatureGroup(name='工业区负荷节点').add_to(m)),
        'general': ('purple', folium.FeatureGroup(name='综合负荷节点').add_to(m)),
        'Unknown': ('gray', folium.FeatureGroup(name='其他母线').add_to(m))
    }

    for bus_pp_id, bus_data in net.bus.iterrows():
        bus_oringin_id = int(bus_data['original_bus_no'])
        node_type = net.bus.at[bus_pp_id,'type']
        geo_str = bus_data['geo']
        lat, lng = get_geo_data(geo_str)
        color, group = type_colors[node_type]

        vm_part = ""
        if vm_label:
            try:
                p_mw = net.res_bus.at[bus_pp_id, 'p_mw']
                q_mvar = net.res_bus.at[bus_pp_id, 'q_mvar']
                vm_part = f"<br><b>p_mw:</b> {p_mw:.3f} <b>q_mvar:</b> {q_mvar:.2f}"
            except Exception:
                vm_part = ""

        popup_html = (
            f"<b>bus_pp_id:</b> {bus_pp_id}"
            f"<br><b>bus_origin_id:</b> {bus_oringin_id}"
            f"<br><b>Type:</b> {node_type.capitalize()}"
            f"{vm_part}"
        )
        # 发电机节点
        if bus_pp_id in gen_buses:
            marker = folium.RegularPolygonMarker(
                location=[lat, lng],
                radius=15,
                color=color,
                fill=True,
                fill_color='yellow',
                fill_opacity=0.7,
                number_of_sides=3,  # 设置为三角形
                popup=popup_html
            ).add_to(group)
            # marker.popup.open()
        else:
            marker = folium.CircleMarker(
                location=[lat, lng], radius=4, color=color, fill=True, fill_color=color,
                fill_opacity=0.7,
                popup=popup_html
            ).add_to(group)
    for _, line_row in net.line.iterrows():
        from_bus_id = int(net.bus.at[line_row['from_bus'], 'original_bus_no'])
        to_bus_id = int(net.bus.at[line_row['to_bus'], 'original_bus_no'])
        from_bus_lat, from_bus_lon = get_geo_data(net.bus.at[line_row['from_bus'], 'geo'])
        to_bus_lat, to_bus_lon = get_geo_data(net.bus.at[line_row['to_bus'], 'geo'])
        folium.PolyLine(
            locations=[(from_bus_lat, from_bus_lon), (to_bus_lat, to_bus_lon)],
            color="gray", weight=1.5, opacity=0.8
        ).add_to(line_group)
    folium.LayerControl().add_to(m)
    m.save(output_filename)
    print(f"地图可视化成功！请在浏览器中打开文件: {output_filename}")

'''
将发电机的数据写入csv文件
'''
def write_gen(net):
    """
       将 pandapower 中的发电机（net.gen）导出为 CSV。
       - csv_path: 导出的文件路径
       - bus_df:   包含 bus 元信息（如 original_bus_no）的 DataFrame，可选
       - bus_coords_map: {original_bus_no: {"lat":..., "lon":...}}，可选
       - bus_to_type_map: {original_bus_no: "industrial"/"commercial"/...}，可选
       """
    csv_path = "./panyu_data/gens.csv"
    # 需要导出的列（含成本列）
    cost_cols = ["cp0_eur", "cp1_eur_per_mw", "cp2_eur_per_mw2",
                 "cq0_eur", "cq1_eur_per_mvar", "cq2_eur_per_mvar2"]
    base_cols = ["name", "bus_pp", "bus_original", "p_mw", "vm_pu",
                 "min_q_mvar", "max_q_mvar", "min_p_mw", "max_p_mw",
                 "controllable", "in_service", "node_type"]
    keep_cols = base_cols + cost_cols
    # 没有发电机时，就写一个表头输出就完了
    if net.gen.empty:
        pd.DataFrame(columns=keep_cols).to_csv(csv_path, index=False, encoding="utf-8-sig")
        return

    gen = net.gen.copy()
    gen["bus_pp"] = gen.bus  # pandapower 内部 bus 索引

    # 关联 original_bus_no（如果提供了 bus_df 且包含该列）
    gen["bus_original"] = np.nan
    if net.bus is not None:
        # 假设 bus_df.index == net.bus.index，并且有 original_bus_no 列
        if "original_bus_no" in net.bus.columns:
            # bus_df["original_bus_no"]得到的是一个series
            # .map()在pandas里是一个元素级映射，用来把series中的每个值映射成另一个值
            gen["bus_original"] = gen["bus_pp"].map(net.bus["original_bus_no"])

    # # 关联自定义节点类型（如果提供了 bus_to_type_map）
    # gen["node_type"] = np.nan
    # if bus_to_type_map is not None and "bus_original" in gen:
    #     def _get_type(x):
    #         try:
    #             return bus_to_type_map.get(int(x), np.nan)
    #         except Exception:
    #             return np.nan
    #
    #     gen["node_type"] = gen["bus_original"].apply(_get_type)

    # 并入gen的poly_cost(只取et==‘gen’)
    for c in cost_cols:
        gen[c] = np.nan  # 先占位，确保列存在

    if hasattr(net, "poly_cost") and not net.poly_cost.empty:
        # 只挑选出发电机的节点
        pc_gen = net.poly_cost[net.poly_cost["et"] == "gen"]
        if not pc_gen.empty:
    #         pc_gen.element 是 bus_pp
            for _,row in pc_gen.iterrows():
                bus_pp = int(row["element"])
                idxs = gen.index[gen["bus_pp"] == bus_pp]
                if len(idxs) == 0:
                    continue  # 找不到就跳过；也可以选择 raise

                idx = idxs[0]  # 只取第一个
                for c in cost_cols:
                    if c in pc_gen.columns:
                        gen.at[idx, c] = row[c]
    # 补齐缺列
    for col in keep_cols:
        if col not in gen.columns:
            gen[col] = np.nan

    # 可空整型，避免写入 1.0 之类
    for c in ["bus_pp", "bus_original"]:
        gen[c] = gen[c].astype("Int64")
    # 导出
    gen[keep_cols].to_csv(csv_path, index=False, encoding="utf-8-sig")
    # 只保留后续重建所需且有用的辅助列

def create_gens_from_csv(net,csv_path):
    '''
    读取csv文件，重建发电机
    :param net: 网络信息
    :param csv_path: 路径信息
    '''
    df = pd.read_csv(csv_path)

    # 可能出现在csv里的成本列
    cost_cols = ["cp0_eur", "cp1_eur_per_mw", "cp2_eur_per_mw2",
                 "cq0_eur", "cq1_eur_per_mvar", "cq2_eur_per_mvar2"]
    have_cost_cols = [c for c in cost_cols if c in df.columns]
    # index=False,迭代时不包含行索引，只返回DataFrame的列值
    for row in df.itertuples(index = False):
#         决定将要使用的bus索引
        if pd.isna(row.bus_pp):
            continue

        pp_bus = int(row.bus_pp)

        # 安全地取参数，缺省值与 pp.create_gen 对齐
        kwargs = {
            "bus": pp_bus,
            "p_mw": float(0.0 if pd.isna(row.p_mw) else row.p_mw),
            "vm_pu": float(1.0 if pd.isna(row.vm_pu) else row.vm_pu),
            "name": None if pd.isna(row.name) else str(row.name),
            "min_q_mvar": None if pd.isna(row.min_q_mvar) else float(row.min_q_mvar),
            "max_q_mvar": None if pd.isna(row.max_q_mvar) else float(row.max_q_mvar),
            "min_p_mw": None if pd.isna(row.min_p_mw) else float(row.min_p_mw),
            "max_p_mw": None if pd.isna(row.max_p_mw) else float(row.max_p_mw),
            "controllable": False if pd.isna(row.controllable) else bool(row.controllable),
            "in_service": True if pd.isna(row.in_service) else bool(row.in_service),
        }

        # 创建发电机
        gen_idx = pp.create_gen(net, **{k: v for k, v in kwargs.items() if v is not None})

        if have_cost_cols:
            cvals = {}
            for c in cost_cols:
                if c in df.columns:
                    val = getattr(row,c)
                    if not pd.isna(val):
                        cvals[c] = float(val)
            if cvals:
                pp.create_poly_cost(net,element=pp_bus,et="gen",**cvals)
'''
删除某个bus节点的shunt
'''
def drop_shunt(net,bus_pp_id):
    shunt_idx = net.shunt.index[net.shunt.bus == bus_pp_id]
    if len(shunt_idx):
        tb.drop_elements(net,"shunt",shunt_idx)


# def add_single_shunt(net,bus_pp_id):
#     pp.create_shunt(net,bus=bus_pp_id,p_mw=0.0,q_mvar=)
'''
得到异常节点
res_bus:潮流计算结果
bus_map:现实节点编号和pp网络中的节点编号的映射
'''
def get_exception_node(net, res_bus, bus_map):
    exception_p_nodes = []
    exception_q_nodes = []

    # 遍历 res_bus 中的每个节点
    for row in net.res_bus.itertuples():
        # 获取当前节点的 bus_idx
        bus_idx = row.Index  # 当前 bus 节点的索引

        # 查找 net.load 中与当前 bus_idx 相同的负载节点
        load_idx = net.load[net.load['bus'] == bus_idx].index

        if not load_idx.empty:
            # 获取该节点的 max_p_mw 和 min_p_mw
            max_p_mw = net.load.at[load_idx[0], 'max_p_mw']
            min_p_mw = net.load.at[load_idx[0], 'min_p_mw']

            # 获取该节点的 max_q_mvar 和 min_q_mvar
            max_q_mvar = net.load.at[load_idx[0], 'max_q_mvar']
            min_q_mvar = net.load.at[load_idx[0], 'min_q_mvar']

            # 获取该节点的 original_bus_no（原始节点编号）
            abnormal_origin_bus = net.bus.loc[bus_idx, 'original_bus_no']

            # 判断是否有功功率超出最大或最小限制
            if row.p_mw > max_p_mw  :
                exception_p_nodes.append(bus_idx)
                print(f"Exception: original_bus_id {abnormal_origin_bus}, "
                      f"pp_Bus_id {bus_idx} - p_mw: {row.p_mw} > max_p_mw: {max_p_mw}")
            elif row.p_mw < min_p_mw:
                exception_p_nodes.append(bus_idx)
                print(f"Exception: original_bus_id {abnormal_origin_bus}, "
                      f"pp_Bus_id {bus_idx} - p_mw: {row.p_mw} < min_p_mw: {min_p_mw}")
            # 判断是否无功功率超出最大或最小限制
            if row.q_mvar > max_q_mvar:
                exception_q_nodes.append(bus_idx)
                print(f"Exception: original_bus_id {abnormal_origin_bus}, "
                      f"pp_Bus_id {bus_idx} - q_mvar: {row.q_mvar} > max_q_mvar: {max_q_mvar}")
            elif row.q_mvar < min_q_mvar:
                exception_q_nodes.append(bus_idx)
                print(f"Exception: original_bus_id {abnormal_origin_bus}, "
                      f"pp_Bus_id {bus_idx} - q_mvar: {row.q_mvar} < min_q_mvar: {min_q_mvar}")
    # 在循环外部返回结果
    return exception_p_nodes, exception_q_nodes

'''
画出异常节点的函数，方便确定分析节点潮流计算无功功率或有功功率过高的问题
bus_df:bus节点的坐标数据
abnormal_p_node:有功功率异常的节点
abnormal_q_node:无功功率异常的节点
'''
def draw_exception_node(net, bus_df,abnormal_p_node,abnormal_q_node,bus_coords_map,
                        bus_to_type_map):
    print("\n正在使用 Folium 生成交互式地图...")
    # 计算电网中所有母线节点的地理中心位置，然后将这个位置作为地图的中心点
    map_center = [bus_df['lat'].mean(), bus_df['lon'].mean()]
    # 使用Folium创建一个交互式地图，并设置地图的中心位置、缩放级别以及底图类型
    # tiles色湖之底图的类型，OpenStreetMap 是一个开源地图数据源
    m = folium.Map(location=map_center, zoom_start=11, tiles='OpenStreetMap')
    # 创建一个线路图层添加到交互式地图m上
    line_group = folium.FeatureGroup(name='线路 (Lines)').add_to(m)
    # folium.FeatureGroup是指创建一个FeatureGroup，表示这一类型的节点组，并将其添加到地图m上
    type_colors = {
        'residential': ('blue', folium.FeatureGroup(name='居民区负荷节点').add_to(m)),
        'commercial': ('green', folium.FeatureGroup(name='商业区负荷节点').add_to(m)),
        'industrial': ('red', folium.FeatureGroup(name='工业区负荷节点').add_to(m)),
        'general': ('purple', folium.FeatureGroup(name='综合负荷节点').add_to(m)),
        'Unknown': ('gray', folium.FeatureGroup(name='其他母线').add_to(m))
    }

    #   提取索引并转换为列表，这些索引是pp网络中的索引，我要得到他们真实位置的索引
    abnormal_p_index = abnormal_p_node.index.tolist()
    abnormal_q_index = abnormal_q_node.index.tolist()

    # 找到 net.bus 中对应的 original_bus_no
    abnormal_p_origin_bus = net.bus.loc[net.bus.index.isin(abnormal_p_index), 'original_bus_no'].tolist()
    abnormal_q_origin_bus = net.bus.loc[net.bus.index.isin(abnormal_q_index), 'original_bus_no'].tolist()

    # 给两个列表去重
    abnormal_p_origin_bus = list(set(abnormal_p_origin_bus))
    abnormal_q_origin_bus = list(set(abnormal_q_origin_bus))

    # 把异常的节点都高亮显示
    for index, bus_data in net.bus.iterrows():
        bus_oringin_id = int(bus_data['original_bus_no'])
        node_type = bus_to_type_map.get(bus_oringin_id, 'Unknown')
        if bus_oringin_id in bus_coords_map:
            coords = bus_coords_map[bus_oringin_id]
            color, group = type_colors[node_type]
            # 有功负荷有问题的节点
            if bus_oringin_id in abnormal_p_origin_bus:
                marker = folium.RegularPolygonMarker(
                    location=[coords['lat'], coords['lon']],
                    radius=15,
                    color=color,
                    fill=True,
                    fill_color='yellow',
                    fill_opacity=0.7,
                    number_of_sides=3,  # 设置为三角形
                    popup=f"<b>bus_pp_id:</b> {index}<br> <b>bus_oringin_id:</b>"
                          f" {bus_oringin_id}<br><b>Type:</b> {node_type.capitalize()}"
                ).add_to(group)
                # marker.popup.open()
            elif bus_oringin_id in abnormal_q_origin_bus:
                #     无功负荷有问题的节点
                marker = folium.Polygon(
                    locations=[
                        [coords['lat'] + 0.001, coords['lon'] - 0.001],  # 左下角
                        [coords['lat'] + 0.001, coords['lon'] + 0.001],  # 右下角
                        [coords['lat'] - 0.001, coords['lon'] + 0.001],  # 右上角
                        [coords['lat'] - 0.001, coords['lon'] - 0.001],  # 左上角
                    ],
                    color=color,
                    fill=True,
                    fill_color='yellow',  # 填充颜色
                    fill_opacity=0.7,
                    popup=f"<b>bus_pp_id:</b> {index}<br> <b>bus_oringin_id:</b>"
                          f" {bus_oringin_id}<br><b>Type:</b> {node_type.capitalize()}"
                ).add_to(group)
            else:
                marker = folium.CircleMarker(
                    location=[coords['lat'], coords['lon']], radius=4, color=color, fill=True, fill_color=color,
                    fill_opacity=0.7,
                    popup=f"<b>bus_pp_id:</b> {index}<br> <b>bus_oringin_id:</b>"
                          f" {bus_oringin_id}<br><b>Type:</b> {node_type.capitalize()}"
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
    output_filename = "panyu_grid_abnormal_visualization.html"
    m.save(output_filename)
    print(f"地图可视化成功！请在浏览器中打开文件: {output_filename}")

def create_ext(net,source_bus_hv_id,dist_bus_lv_id,bus_map):
    '''
    创建外部电网和变压器
    - net:pandapower网络
    - source_bus_hv_id:高压侧
    - dist_bus_lv_id:低压侧
    - bus_map:id映射
    '''
    hv_bus_idx = bus_map[source_bus_hv_id]
    # net.bus.loc[]用于访问单个元素、行、列或切片，或者多列
    # net.bus.at[]用于访问单个元素
    net.bus.loc[hv_bus_idx, 'vn_kv'] = 220.0
    # pp.create_ext_grid(net, bus=hv_bus_idx, vm_pu=1.01,
    #                    max_p_mw=5000, min_p_mw=0,
    #                    max_q_mvar=3000, min_q_mvar=-3000)
    pp.create_ext_grid(net, bus=hv_bus_idx, vm_pu=1.01)
    # 设置外部电网的价格
    costeg = pp.create_poly_cost(net, 0, 'ext_grid', cp1_eur_per_mw=12)
    pp.create_transformer_from_parameters(net,
                                          hv_bus=hv_bus_idx,
                                          lv_bus=bus_map[dist_bus_lv_id],
                                          sn_mva=5000,
                                          vn_hv_kv=220.0,
                                          vn_lv_kv=110.0,
                                          vk_percent=12.5,
                                          vkr_percent=0.4, pfe_kw=100,
                                          i0_percent=0.5)
