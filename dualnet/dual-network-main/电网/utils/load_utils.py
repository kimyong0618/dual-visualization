import pandas as pd
import pandapower as pp
import ast  # 用于安全解析字符串为列表
import re  # 用于从负载名称中提取bus_id
# 新增函数：从loads.csv读取数据创建负荷元件
def create_loads_from_csv(net, csv_path, bus_map):
    """
    从loads.csv文件读取负荷信息并在电网模型中创建负荷元件

    参数:
        net: pandapower网络对象
        loads_df: 包含负荷数据的DataFrame
        bus_map: 原始母线编号到pandapower索引的映射字典
        bus_to_type_map: 母线编号到节点类型的映射字典
    """
    loads_df = pd.read_csv(csv_path)
    for _, row in loads_df.iterrows():
        bus_id = row['bus_id']  # 从CSV读取母线编号
        if bus_id in bus_map:  # 验证母线是否存在于电网模型中
            # 获取pandapower内部的母线索引
            bus_pp_id = bus_map[bus_id]
            # 从CSV读取有功功率和无功功率
            p_mw = row['p_mw']
            q_mvar = row['q_mvar']

            # 解析有功功率上下限（处理带方括号的字符串）
            # 示例："[10.3895, 37.4023]" → 转换为 [10.3895, 37.4023]
            p_range_str = row['[min_p_mw,max_p_mw]'].strip()  # 去除首尾空格
            p_range = ast.literal_eval(p_range_str)  # 安全解析为列表
            min_p_mw, max_p_mw = float(p_range[0]), float(p_range[1])  # 提取并转换为浮点数

            # 解析无功功率上下限（同上）
            q_range_str = row['[min_q_mvar, max_q_mvar]'].strip()
            q_range = ast.literal_eval(q_range_str)
            min_q_mvar, max_q_mvar = float(q_range[0]), float(q_range[1])

            # 确定节点类型（用于负荷名称标识）
            node_type = net.bus.at[bus_pp_id,'type']
            # 创建负荷元件
            pp.create_load(
                net,
                bus=bus_pp_id,
                p_mw=p_mw,
                q_mvar=q_mvar,
                max_p_mw=max_p_mw,
                min_p_mw=min_p_mw,
                max_q_mvar=max_q_mvar,
                min_q_mvar=min_q_mvar,
                name=f"{node_type.capitalize()} Load at Bus {bus_id}"
            )
    print(f"已从loads.csv创建{len(loads_df)}个负荷元件")

# 新增函数：根据bus_id查询对应充电站的负载
def calculate_load(stations_file_path, target_bus_id, default=1):
    """
    从Stations_Information.csv读取数据，根据输入的bus_id返回对应充电站的负载
    参数:
        stations_file_path: Stations_Information.csv文件的路径
        target_bus_id: 需要查询的bus_id
    返回:
        输出对应负载值（float），若未找到则返回None
    """

    try:
        # 读取Stations_Information.csv文件
        stations_df = pd.read_csv(stations_file_path)

        # 检查必要列是否存在
        required_columns = ['bus_id', 'load']
        if not all(col in stations_df.columns for col in required_columns):
            raise ValueError("Stations_Information.csv缺少必要的列（bus_id或load）")

        # 筛选目标bus_id对应的行
        target_row = stations_df[stations_df['bus_id'] == target_bus_id]

        if len(target_row) == 0:
            print(f"未找到bus_id为{target_bus_id}的记录")
            return None
        elif len(target_row) > 1:
            print(f"警告：bus_id为{target_bus_id}存在多条记录，将返回第一条的负载值")

        # 返回对应的负载值
        if default == 1:
            load_value = target_row.iloc[0]['load']
        else:
            load_value = target_row.iloc[0]['load'] * target_row.iloc[0]['mapping']
        print(f"bus_id为{target_bus_id}的负载值为：{load_value}")
        return load_value

    except FileNotFoundError:
        print(f"错误：找不到文件 {stations_file_path}")
        return None
    except Exception as e:
        print(f"查询负载时发生错误：{e}")
        return None


def update_load(net, loads_file_path, target_load_id):
    """
    通过load_id从电网模型(net)中读取对应负载的功率上下限，更新到loads.csv中
    参数:
        net: pandapower网络对象（包含负载元件）
        loads_file_path: loads.csv文件的路径
        target_load_id: 需要更新的load_id
    返回:
        无返回值，直接修改loads.csv文件
    """

    try:
        # 1. 读取loads.csv并检查目标load_id是否存在
        loads_df = pd.read_csv(loads_file_path)
        required_columns = ['load_id', 'bus_id', '[min_p_mw,max_p_mw]', '[min_q_mvar, max_q_mvar]']
        if not all(col in loads_df.columns for col in required_columns):
            raise ValueError("loads.csv缺少必要的列（load_id、bus_id、功率上下限列）")

        # 定位目标load_id在CSV中的行
        target_csv_row = loads_df[loads_df['load_id'] == target_load_id]
        if len(target_csv_row) == 0:
            print(f"错误：loads.csv中未找到load_id={target_load_id}的记录")
            return
        csv_idx = target_csv_row.index[0]
        target_bus_id = target_csv_row.iloc[0]['bus_id']  # 获取该load_id对应的bus_id

        # 2. 从电网模型(net)中找到对应bus_id的负载
        # 从负载名称中提取bus_id（负载名称格式："Residential Load at Bus 123"）
        bus_id_pattern = re.compile(r"Bus (\d+)")  # 匹配"Bus 数字"格式
        target_net_load = None

        for load_idx, load in net.load.iterrows():
            load_name = load['name']
            match = bus_id_pattern.search(load_name)
            if not match:
                continue  # 跳过名称格式不符合的负载
            load_bus_id = int(match.group(1))  # 提取负载对应的bus_id

            if load_bus_id == target_bus_id:
                target_net_load = load
                break  # 找到匹配的负载

        if target_net_load is None:
            print(f"错误：电网模型中未找到bus_id={target_bus_id}对应的负载（对应load_id={target_load_id}）")
            return

        # 3. 提取电网模型中负载的功率上下限
        # 上下限保留 4 位小数，与loads.csv原格式一致
        min_p = round(target_net_load['min_p_mw'], 4)
        max_p = round(target_net_load['max_p_mw'], 4)
        min_q = round(target_net_load['min_q_mvar'], 4)
        max_q = round(target_net_load['max_q_mvar'], 4)

        # 4. 更新loads.csv中目标load_id的行
        loads_df.at[csv_idx, '[min_p_mw,max_p_mw]'] = f"[{min_p}, {max_p}]"
        loads_df.at[csv_idx, '[min_q_mvar, max_q_mvar]'] = f"[{min_q}, {max_q}]"
        loads_df.to_csv(loads_file_path, index=False)

        print(f"成功更新load_id={target_load_id}的功率上下限：")
        print(f"有功范围：[{min_p}, {max_p}] MW，无功范围：[{min_q}, {max_q}] MVar")
        print(f"文件已保存至：{loads_file_path}")

    except FileNotFoundError:
        print(f"错误：找不到文件 {loads_file_path}")
    except Exception as e:
        print(f"更新失败：{e}")