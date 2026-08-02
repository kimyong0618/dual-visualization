import pandas as pd
import pandapower as pp
import folium
import numpy as np
import pandapower.toolbox as tb

def create_compensation_shunt(net):
    '''
    给所有商业区和工业区的节点添加电容作为无功补偿
    - net:
    '''
    for bus_pp_id, bus_data in net.bus.iterrows():
        node_type = net.bus.at[bus_pp_id, 'type']
        if node_type in ['commercial', 'industrial']:
            pp.create_shunt(net, bus_pp_id, p_mw=0, q_mvar=-50.0)

def write_shunt(net):
    csv_path = "./panyu_data/shunts.csv"
    wanted = ['bus', 'q_mvar', 'p_mw', 'in_service',
               'v_mva_min', 'v_mva_max']
    cols = [c for c in wanted if c in net.shunt.columns]
    bus_df = net.shunt[cols].copy()

    # 把原始pandapower作为bus_pp_id,rename就是将列名index改为bus_pp_id
    # bus_df = bus_df.reset_index().rename(columns={'index': 'bus_pp_id'})
    bus_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    return bus_df

def creat_shunts_from_csv(net, csv_path):
    '''

    - net: pandapower电网
    - csv_path: buses.csv路径
    '''
    df = pd.read_csv(csv_path)

    for _, r in df.iterrows():
        bus_pp_id = int(r["bus"])if "bus" in df.columns and pd.notna(r["bus"]) else None
        q_mvar = float(r["q_mvar"]) if "q_mvar" in df.columns else None
        p_mw = float(r["p_mw"]) if "p_mw" in df.columns else None
        v_mva_min = float(r["v_mva_min"]) if "v_mva_min" in df.columns else None
        v_mva_max = float(r["v_mva_max"]) if "v_mva_max" in df.columns else None
        pp.create_shunt(net, bus_pp_id, q_mvar=q_mvar, p_mw=p_mw, v_mva_min=v_mva_min, v_mva_max=v_mva_max)
