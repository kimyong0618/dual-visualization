import pandas as pd
import json
import numpy as np

def calculate_distance(lat1, lon1, lat2, lon2):
    """计算两点间的近似直线距离"""
    return np.sqrt((lat1 - lat2)**2 + (lon1 - lon2)**2)

def main():
    print("1. 正在读取充电站数据 stations.csv...")
    stations_df = pd.read_csv('stations.csv')
    
    print("2. 正在读取电网母线数据 buses.csv...")
    grid_df = pd.read_csv('buses.csv', low_memory=False, on_bad_lines='skip')
    buses = grid_df[grid_df['bus_pp_id'].notna() & grid_df['geo'].notna()].copy()
    
    print(f"-> 成功提取到 {len(buses)} 个有效电网节点。")
    
    # 提取电网节点的坐标
    bus_list = []
    for _, row in buses.iterrows():
        bus_id = int(float(row['bus_pp_id']))
        geo_str = str(row['geo']).replace("'", '"')
        try:
            geo_dict = json.loads(geo_str)
            # buses.csv 里的 geo 是 [经度lon, 纬度lat]
            b_lon, b_lat = geo_dict['coordinates']
            bus_list.append({'bus_id': bus_id, 'lat': b_lat, 'lon': b_lon})
        except Exception as e:
            continue
            
    # 开始匹配
    print("3. 开始为充电站分配最近的电网节点...")
    matched_buses = []
    
    for _, station in stations_df.iterrows():
        s_lat, s_lon = station['lat'], station['lon']
        min_dist = float('inf')
        closest_bus_id = None
        
        # 遍历所有电网节点找最近的
        for bus in bus_list:
            dist = calculate_distance(s_lat, s_lon, bus['lat'], bus['lon'])
            if dist < min_dist:
                min_dist = dist
                closest_bus_id = bus['bus_id']
                
        matched_buses.append(closest_bus_id)
        
    # 添加到原始 DataFrame
    stations_df['power_bus_id'] = matched_buses
    
    # 保存结果
    output_file = 'stations_large_coupled.csv'
    stations_df.to_csv(output_file, index=False)
    print(f"\n匹配完成！已生成新文件: {output_file}")
    print("前 5 行数据预览：")
    print(stations_df.head())

if __name__ == "__main__":
    main()