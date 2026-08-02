#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
assign_buses_partitions.py

将母线 (buses.csv) 根据最近充电站（stations_small_coupled.csv / stations_large_coupled.csv）
映射到充电站的 power_bus_id（作为分区 id）。

输出:
  - buses_assigned_small.csv
  - partitions_by_power_bus_small.csv  (每个 power_bus_id 下的母线列表与数量)
  - buses_assigned_large.csv
  - partitions_by_power_bus_large.csv
"""

import argparse
import json
import math
import re
from collections import defaultdict

import pandas as pd


def haversine_m(lat1, lon1, lat2, lon2):
    """
    Haversine distance (meters) between two points given in decimal degrees.
    """
    R = 6371000.0  # Earth radius in meters
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    c = 2 * math.asin(math.sqrt(a))
    return R * c


def parse_geo_field(geo_value):
    """
    从buses.csv的geo字段解析坐标。
    支持 GeoJSON-like 字符串： {"coordinates":[lon,lat], "type":"Point"}
    返回 (lat, lon) 或 (None, None) 如果无法解析。
    """
    if pd.isna(geo_value):
        return None, None

    # 如果已经是 dict-like (pandas may read it as str), 尝试加载 JSON
    geo_str = str(geo_value).strip()
    # 先尝试 JSON
    try:
        obj = json.loads(geo_str)
        # common formats:
        # {"coordinates":[lon,lat], "type":"Point"}
        if isinstance(obj, dict):
            coords = obj.get("coordinates") or obj.get("coords") or obj.get("geometry", {}).get("coordinates")
            if isinstance(coords, (list, tuple)) and len(coords) >= 2:
                lon = float(coords[0])
                lat = float(coords[1])
                return lat, lon
    except Exception:
        pass

    # 退而求其次，从字符串中提取两个浮点数（先找经度再纬度）
    # 例如: {"coordinates":[113.29068322215669,23.014681436833424], "type":"Point"}
    nums = re.findall(r"[-+]?\d*\.\d+|\d+", geo_str)
    if len(nums) >= 2:
        # 根据观察，格式通常是 [lon, lat]
        try:
            lon = float(nums[0])
            lat = float(nums[1])
            return lat, lon
        except Exception:
            pass

    return None, None


def load_buses(buses_path):
    df = pd.read_csv(buses_path, dtype=str, keep_default_na=False, na_values=[''])
    # 保留原来的 id 字段名可能是 'bus_pp_id'，也可能不同，尝试识别
    # 我们假设有 'bus_pp_id' 列，根据上传样例这是正确的
    if 'bus_pp_id' not in df.columns:
        raise ValueError("buses.csv 中未找到 bus_pp_id 列，请检查文件头。")

    # 解析 geo 字段 -> lat, lon
    if 'geo' in df.columns:
        lat_list = []
        lon_list = []
        for idx, val in df['geo'].items():
            lat, lon = parse_geo_field(val)
            lat_list.append(lat)
            lon_list.append(lon)
        df['lat'] = lat_list
        df['lon'] = lon_list
    else:
        # 如果没有 geo，尝试查找 lat/lon 列名
        lat_col = None
        lon_col = None
        for c in df.columns:
            if c.lower() in ('lat', 'latitude'):
                lat_col = c
            if c.lower() in ('lon', 'lng', 'longitude'):
                lon_col = c
        if lat_col and lon_col:
            df['lat'] = df[lat_col].astype(float)
            df['lon'] = df[lon_col].astype(float)
        else:
            raise ValueError("buses.csv 中既没有 'geo' 字段，也没有可识别的经纬度列。")

    # 将 lat/lon 转为浮点数或 NaN
    df['lat'] = pd.to_numeric(df['lat'], errors='coerce')
    df['lon'] = pd.to_numeric(df['lon'], errors='coerce')

    # 丢弃没有坐标的母线（若不想丢弃可改为保留并标注）
    missing = df['lat'].isna() | df['lon'].isna()
    if missing.any():
        print(f"警告: 发现 {missing.sum()} 条母线缺失坐标，将被忽略。")
        df = df[~missing].copy()

    # 将 bus id 保持为原类型（字符串或数）
    return df


def load_stations(stations_path):
    df = pd.read_csv(stations_path, dtype=str, keep_default_na=False, na_values=[''])
    # 需要 columns: station_id, lat, lon, power_bus_id
    for c in ('station_id', 'lat', 'lon', 'power_bus_id'):
        if c not in df.columns:
            raise ValueError(f"{stations_path} 缺失必要列: {c}")

    df['lat'] = pd.to_numeric(df['lat'], errors='coerce')
    df['lon'] = pd.to_numeric(df['lon'], errors='coerce')
    # 丢弃坐标无效的站点
    missing = df['lat'].isna() | df['lon'].isna()
    if missing.any():
        print(f"警告: 在 {stations_path} 中发现 {missing.sum()} 个站点缺失坐标，已被忽略。")
        df = df[~missing].copy()
    return df


def assign_buses_to_stations(buses_df, stations_df):
    """
    对每个母线，找到最近的站点并返回 assignments DataFrame:
    columns: bus_pp_id, name (if exists), bus_lat, bus_lon,
             assigned_station_id, assigned_power_bus_id, distance_m
    """
    assignments = []
    # 预取站点坐标列表以加速
    station_coords = list(zip(stations_df['lat'].astype(float).tolist(), stations_df['lon'].astype(float).tolist()))
    station_ids = stations_df['station_id'].tolist()
    station_power_bus = stations_df['power_bus_id'].tolist()

    for _, bus in buses_df.iterrows():
        bus_id = bus['bus_pp_id']
        bus_name = bus.get('name', '')
        try:
            bus_lat = float(bus['lat'])
            bus_lon = float(bus['lon'])
        except Exception:
            continue

        min_dist = None
        min_idx = None
        for i, (slat, slon) in enumerate(station_coords):
            d = haversine_m(bus_lat, bus_lon, slat, slon)
            if (min_dist is None) or (d < min_dist):
                min_dist = d
                min_idx = i

        assigned_station_id = station_ids[min_idx]
        assigned_power_bus_id = station_power_bus[min_idx]

        assignments.append({
            'bus_pp_id': bus_id,
            'name': bus_name,
            'bus_lat': bus_lat,
            'bus_lon': bus_lon,
            'assigned_station_id': assigned_station_id,
            'assigned_power_bus_id': assigned_power_bus_id,
            'distance_m': min_dist
        })

    assigned_df = pd.DataFrame(assignments)
    return assigned_df


def summarize_partitions(assigned_df):
    """
    根据 assigned_power_bus_id 汇总:
      - 每个 power_bus_id 对应的母线数量
      - 列出示例母线 id（为简洁取前 N 个）
    返回 DataFrame
    """
    grouped = assigned_df.groupby('assigned_power_bus_id')['bus_pp_id'].agg(list).reset_index()
    grouped['assigned_count'] = grouped['bus_pp_id'].apply(len)
    # 用逗号连接示例（最多 20 个显示）
    grouped['examples'] = grouped['bus_pp_id'].apply(lambda lst: ','.join(lst[:20]))
    grouped = grouped.sort_values('assigned_count', ascending=False).reset_index(drop=True)
    grouped = grouped.rename(columns={'assigned_power_bus_id': 'power_bus_id', 'bus_pp_id': 'bus_list'})
    return grouped[['power_bus_id', 'assigned_count', 'examples', 'bus_list']]


def main():
    parser = argparse.ArgumentParser(description="将母线分区到最近充电站的 power_bus_id")
    parser.add_argument('--buses', default='buses.csv', help='母线文件路径 (默认: buses.csv)')
    parser.add_argument('--stations_small', default='stations_small_coupled.csv', help='小路网站点文件 (默认: stations_small_coupled.csv)')
    parser.add_argument('--stations_large', default='stations_large_coupled.csv', help='大路网站点文件 (默认: stations_large_coupled.csv)')
    parser.add_argument('--out_prefix', default='', help='输出文件名前缀（可选）')
    args = parser.parse_args()

    print("加载母线文件:", args.buses)
    buses_df = load_buses(args.buses)
    print(f"已加载母线数量: {len(buses_df)}")

    # 小路网
    print("\n处理小路网站点:", args.stations_small)
    stations_small_df = load_stations(args.stations_small)
    assigned_small = assign_buses_to_stations(buses_df, stations_small_df)
    out_small_assign = f"{args.out_prefix}buses_assigned_small.csv"
    assigned_small.to_csv(out_small_assign, index=False, encoding='utf-8-sig')
    print("已保存:", out_small_assign)

    summary_small = summarize_partitions(assigned_small)
    out_small_summary = f"{args.out_prefix}partitions_by_power_bus_small.csv"
    # summary 中 bus_list 列可能是列表，转为字符串或另存为单独文件
    # 为了完整性把 bus_list 保存为 JSON 字符串
    summary_small['bus_list'] = summary_small['bus_list'].apply(lambda lst: json.dumps(lst, ensure_ascii=False))
    summary_small.to_csv(out_small_summary, index=False, encoding='utf-8-sig')
    print("已保存:", out_small_summary)
    print(f"小路网: 分区数 {len(summary_small)}, 母线总数 {len(assigned_small)}")

    # 大路网
    print("\n处理大路网站点:", args.stations_large)
    stations_large_df = load_stations(args.stations_large)
    assigned_large = assign_buses_to_stations(buses_df, stations_large_df)
    out_large_assign = f"{args.out_prefix}buses_assigned_large.csv"
    assigned_large.to_csv(out_large_assign, index=False, encoding='utf-8-sig')
    print("已保存:", out_large_assign)

    summary_large = summarize_partitions(assigned_large)
    out_large_summary = f"{args.out_prefix}partitions_by_power_bus_large.csv"
    summary_large['bus_list'] = summary_large['bus_list'].apply(lambda lst: json.dumps(lst, ensure_ascii=False))
    summary_large.to_csv(out_large_summary, index=False, encoding='utf-8-sig')
    print("已保存:", out_large_summary)
    print(f"大路网: 分区数 {len(summary_large)}, 母线总数 {len(assigned_large)}")

    # 简要打印 top10 分区
    print("\n小路网 top10 分区 (power_bus_id, count):")
    print(summary_small[['power_bus_id', 'assigned_count']].head(10).to_string(index=False))

    print("\n大路网 top10 分区 (power_bus_id, count):")
    print(summary_large[['power_bus_id', 'assigned_count']].head(10).to_string(index=False))

    print("\n完成。")

if __name__ == '__main__':
    main()