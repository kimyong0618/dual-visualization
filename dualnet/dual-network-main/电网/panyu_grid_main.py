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
from utils.net_utils import *

print("--- 1. 读取文件创建电网 ---")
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
    # 测试映射函数
    find_nearest_bus(net,[113.29,113])
    # create_compensation_shunt(net)
    draw_gen(net,"./res/panyu_grid_gen_visualization.html",vm_label=False)
    pp.diagnostic(net)



except FileNotFoundError as e:
    print(f"错误：找不到所需文件 - {e}。")
    exit()

print("--- 2.进行潮流计算 ---")
calculate_pf(net)
print("--- 3.进行最优潮流计算 ---")
calculate_opf(net)