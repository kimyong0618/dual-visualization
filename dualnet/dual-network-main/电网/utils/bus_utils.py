import pandas as pd
import pandapower as pp
import numpy as np
import json
import folium

def write_bus(net):
    """
       将 pandapower 中的发电机（net.gen）导出为 CSV。
       - csv_path: 导出的文件路径
       - bus_df:   包含 bus 元信息（如 original_bus_no）的 DataFrame，可选
       - bus_coords_map: {original_bus_no: {"lat":..., "lon":...}}，可选
       - bus_to_type_map: {original_bus_no: "industrial"/"commercial"/...}，可选
       """
    csv_path = "./panyu_data/buses.csv"
    wanted = ['name','vn_kv','type','in_service','geo',
              'original_bus_no','min_vm_pu','max_vm_pu']
    cols = [c for c in wanted if c in net.bus.columns]
    bus_df = net.bus[cols].copy()

    # 把原始pandapower作为bus_pp_id,rename就是将列名index改为bus_pp_id
    bus_df = bus_df.reset_index().rename(columns={'index':'bus_pp_id'})
    bus_df.to_csv(csv_path,index=False,encoding="utf-8-sig")
    return bus_df

# def _parse_geo(val):
#     '''
#     由于pandapower中bus节点的坐标信息是字符串的形式，所以需要解析字符串
#     :param val:
#     '''
#     if pd.isna(val):
#         return None
#     if
def creat_buses_from_csv(net, csv_path):
    '''

    - net: pandapower电网
    - csv_path: buses.csv路径
    '''
    bus_map = {}
    df = pd.read_csv(csv_path)
    if 'vn_kv' not in df.columns:
        raise ValueError("CSV 缺少必需列 vn_kv（create_bus 的必填参数）。")


    for _, r in df.iterrows():
        bus_pp_id = int(r["bus_pp_id"])if "bus_pp_id" in df.columns and pd.notna(r["bus_pp_id"]) else None
        name = r["name"] if "name" in df.columns and pd.notna(r["name"]) else None
        type = r["type"] if "type" in df.columns and isinstance(r["type"], str) and r["type"].strip() else None

        vn_kv = float(r["vn_kv"])
        min_vm = float(r["min_vm_pu"]) if "min_vm_pu" in df.columns else None
        max_vm = float(r["max_vm_pu"]) if "max_vm_pu" in df.columns else None
        in_serv = r["in_service"]
        # 获取坐标
        geodata = r["geo"]
        g = json.loads(geodata)
        x, y = g["coordinates"]
        original_bus_no = int(r["original_bus_no"])
        pp.create_bus(net,index=bus_pp_id, vn_kv=vn_kv, name=name, geodata=(x, y),
                           max_vm_pu=max_vm, min_vm_pu=min_vm)
        net.bus.at[bus_pp_id,'type'] = type
        net.bus.at[bus_pp_id,'original_bus_no'] = original_bus_no
        bus_map[original_bus_no] = bus_pp_id  # 总线索引，方便后续访问和操作
    return bus_map
def get_geo_data(geo_str):
    '''
    解析geo字符串的函数
    :return: lat--纬度，lng--经度
    '''
    geo_data = json.loads(geo_str)
    lat = geo_data['coordinates'][1]  # 获取纬度
    lng = geo_data['coordinates'][0]  # 获取经度
    return lat,lng

def draw_bus(net, add_vm=False, output_filename="./res/panyu_grid_visualization.html"):
    '''

    net:传入网络
    add_vm:是否输出功率信息，若为true，则输出，为false则不输出
    '''
    map_center = [22.9742681072346,113.383156863901991]
    m = folium.Map(location=map_center, zoom_start=11, tiles='OpenStreetMap')
    line_group = folium.FeatureGroup(name='线路 (Lines)').add_to(m)
    type_colors = {
        'residential': ('blue', folium.FeatureGroup(name='居民区负荷节点').add_to(m)),
        'commercial': ('green', folium.FeatureGroup(name='商业区负荷节点').add_to(m)),
        'industrial': ('red', folium.FeatureGroup(name='工业区负荷节点').add_to(m)),
        'general': ('purple', folium.FeatureGroup(name='综合负荷节点').add_to(m)),
        'Unknown': ('gray', folium.FeatureGroup(name='其他母线').add_to(m))
    }
    for bus_pp_id, bus_data in net.bus.iterrows():
        bus_id = int(bus_data['original_bus_no'])
        node_type = net.bus.at[bus_pp_id,'type']
        # 接卸json字符串，获取到坐标信息
        geo_str = bus_data['geo']
        lat,lng = get_geo_data(geo_str)
        color,group = type_colors[node_type]
        vm_part = ""
        if add_vm:
            try:
                p_mw = net.res_bus.at[bus_pp_id, 'p_mw']
                q_mvar = net.res_bus.at[bus_pp_id, 'q_mvar']
                vm_part = f"<br><b>p_mw:</b> {p_mw:.3f} <b>q_mvar:</b> {q_mvar:.2f}"
            except Exception:
                vm_part = ""
        popup_html = (
            f"<b>bus_pp_id:</b> {bus_pp_id}"
            f"<br><b>bus_origin_id:</b> {bus_id}"
            f"<br><b>Type:</b> {node_type.capitalize()}"
            f"{vm_part}"
        )
        folium.CircleMarker(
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

def delete_buses(net,buses,bus_map):
    # buses里的节点是bus_pp_id
    # bus_map是将bus_origin_id映射到bus_pp_id
    # pp.drop_buses(net, buses)
    for bus in buses:
        # 这里有问题，修改一下
        del bus_map[net.bus.at[bus,'original_bus_no']]
    pp.drop_buses(net, buses)


