import pandas as pd
import pandapower as pp
import json
import math

def write_line(net):
    """
       将 pandapower 中的线路（net.line）导出为 CSV。
       - line_params: 线路参数，可选
    """
    csv_path = './panyu_data/line.csv'
    line_data = net.line[["from_bus", "to_bus", "length_km", "r_ohm_per_km", "x_ohm_per_km", "c_nf_per_km", "max_i_ka", "name"]]
    # 创建DataFrame并保存为CSV文件
    line_data.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"线路信息已保存到 {csv_path}")

# 从csv文件读取并创建线路
def create_lines_from_csv(net,csv_path):
    """
       从 CSV 文件中读取线路信息并创建 pandapower 中的线路。
       - csv_path: CSV 文件路径
       - line_params: 线路参数，可选
    """
    df = pd.read_csv(csv_path)
    for _,row in df.iterrows():
        from_bus_no, to_bus_no = row["from_bus"], row["to_bus"]
        if from_bus_no is not None and to_bus_no is not None:
            line_params = {
                "r_ohm_per_km": row["r_ohm_per_km"],
                "x_ohm_per_km": row["x_ohm_per_km"],
                "c_nf_per_km": row["c_nf_per_km"],
                "max_i_ka": row["max_i_ka"]
            }
            pp.create_line_from_parameters(
                net, from_bus=from_bus_no, to_bus=to_bus_no,
                length_km=row["length_km"], **line_params,
                name=row["name"]
            )

def get_geo_data(geo_str):
    '''
    解析geo字符串的函数
    :return: lat--纬度，lng--经度
    '''
    geo_data = json.loads(geo_str)
    lat = geo_data['coordinates'][1]  # 获取纬度
    lng = geo_data['coordinates'][0]  # 获取经度
    return lat,lng

'''
根据经纬度算出距离
'''
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0088  # 地球平均半径，km
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi  = math.radians(lat2 - lat1)
    dlamb = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlamb/2)**2
    return 2 * R * math.asin(math.sqrt(a))


def get_dis(net,from_b, to_b, bus_map):
    '''
    net:bus网络
    from_b: 起点的bus_id
    to_b: 终点的bus_id
    return:以km为单位的距离
    '''
    from_b_pp, to_b_pp = bus_map[from_b], bus_map[to_b]
    from_lat, from_lng = get_geo_data(net.bus.at[from_b_pp, 'geo'])
    to_lat, to_lng = get_geo_data(net.bus.at[to_b_pp, 'geo'])
    return haversine_km(from_lat, from_lng, to_lat, to_lng)

'''
可以一次添加多个线路，也可以添加单个线路
'''
def add_line(net,lines_to_add,line_params,bus_map,raise_on_error=False):
    successes, failures = 0, []
    for i, (from_b, to_b) in enumerate(lines_to_add):
        # 防止有时候节点写错了还添加了线路
        try:
            if from_b not in bus_map or to_b not in bus_map:
                missing = [k for k in (from_b, to_b) if k not in bus_map]
                raise KeyError(f"bus_map 缺少映射: {missing}")
            # from_b_pp, to_b_pp = bus_map[from_b], bus_map[to_b]
            # from_lat, from_lng = get_geo_data(net.bus.at[from_b_pp,'geo'])
            # to_lat, to_lng = get_geo_data(net.bus.at[to_b_pp, 'geo'])
            length_km = get_dis(net,from_b, to_b, bus_map)
            pp.create_line_from_parameters(net, from_bus=bus_map[from_b],
                                                to_bus=bus_map[to_b],
                                                length_km=length_km ,
                                                **line_params,
                                                name=f"Line {from_b}-{to_b}")
            successes += 1
        except Exception as e:
            msg = (f"[第{i}条] 添加失败: {from_b}->{to_b} | "
                   f"bus_pp索引: {bus_map.get(from_b)}->{bus_map.get(to_b)} | "
                   f"错误: {repr(e)}")
            print(msg)
            failures.append({"idx": i, "from_b": from_b, "to_b": to_b, "error": repr(e)})
            if raise_on_error:
                raise
    return successes,failures

