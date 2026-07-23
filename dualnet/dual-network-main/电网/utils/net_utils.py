import pandas as pd
import pandapower as pp
from utils.bus_utils import draw_bus
from scipy.spatial.distance import cdist
import numpy as np
import json

'''
进行潮流计算
'''
def calculate_pf(net):
    try:
        print("\n运行潮流计算...")
        pp.runpp(net)
        print("潮流计算成功！")
        draw_bus(net,True,output_filename="./res/panyu_grid_pf_visualization.html")
    except Exception as e:
        print(f"\n潮流计算失败: {e}")

def calculate_opf(net):
    # 进行最优潮流计算
    try:
        print("\n进行最优潮流计算...")
        pp.runopp(net, verbose=True, delta=1e-16)
        print("最优潮流计算成功！")
        draw_bus(net, True,output_filename="./res/panyu_grid_opf_visualization.html")
    except Exception as e:
        print(f"\n最优潮流计算失败: {e}")



def find_nearest_bus(net, location):
    """
    根据单个经纬度坐标（列表或数组）找到 Pandapower 网络中最近的 bus 节点。

    参数:
        net: pandapower 网络对象，要求 net.bus 中包含 'geo' 列，存储经纬度信息。
        location: list 或 np.ndarray，形如 [lng, lat] 或 [[lng, lat]]

    返回:
        最近的 bus_id（即 net.bus 的索引）
    """

    # 👉 统一处理输入格式
    location = np.array(location, dtype=float)

    # 如果是一维列表 [lng, lat]，自动转成二维数组 [[lng, lat]]
    if location.ndim == 1:
        if location.shape[0] != 2:
            raise ValueError("location 列表必须包含两个值：[lng, lat]")
        location = location.reshape(1, 2)
    elif location.ndim != 2 or location.shape[1] != 2:
        raise ValueError("location 必须是形状为 (1, 2) 或 (n, 2) 的数组")

    # 使用 json 模块从 geo 列提取经度和纬度信息
    def extract_lng(x):
        try:
            geo_dict = json.loads(x)
            return geo_dict['coordinates'][0]
        except (json.JSONDecodeError, KeyError, IndexError):
            return np.nan

    def extract_lat(x):
        try:
            geo_dict = json.loads(x)
            return geo_dict['coordinates'][1]
        except (json.JSONDecodeError, KeyError, IndexError):
            return np.nan

    # 提取 bus 节点的经纬度 (n, 2)
    bus_lng = net.bus['geo'].apply(extract_lng).to_numpy()
    bus_lat = net.bus['geo'].apply(extract_lat).to_numpy()

    # 将经纬度合并为 (n, 2)
    bus_coords = np.column_stack((bus_lng, bus_lat))

    # 计算距离矩阵 (1, n)
    distances = cdist(location, bus_coords, metric='euclidean')[0]

    # 找到最近的 bus 节点索引
    nearest_index = np.argmin(distances)

    # 获取 bus_id
    nearest_bus_id = net.bus.index[nearest_index]

    return nearest_bus_id