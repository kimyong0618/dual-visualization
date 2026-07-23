import sys
import os
import pandapower as pp
print("PYTHON =", sys.executable)
def check_system_stability(net):
    print("\n========== 电网稳定性检查报告 ==========")
    
    # 1. 检查电压越限
    over_voltage = net.res_bus[net.res_bus.vm_pu > 1.05]
    under_voltage = net.res_bus[net.res_bus.vm_pu < 0.95]
    
    if len(over_voltage) > 0 or len(under_voltage) > 0:
        print(f"[警告] 电压异常节点数: {len(over_voltage) + len(under_voltage)}")
        if len(under_voltage) > 0:
            print(f"   - 电压过低节点 (Top 5): \n{under_voltage['vm_pu'].head(5)}")
    else:
        print("[通过] 所有节点电压在正常范围内 (0.95-1.05 p.u.)")

    # 2. 检查线路过载
    overloaded_lines = net.res_line[net.res_line.loading_percent > 100]
    high_load_lines = net.res_line[(net.res_line.loading_percent > 80) & (net.res_line.loading_percent <= 100)]
    
    if len(overloaded_lines) > 0:
        print(f"[危险] 线路过载数量: {len(overloaded_lines)}")
        print(f"   - 过载最严重线路: \n{overloaded_lines.sort_values('loading_percent', ascending=False).head(5)}")
    elif len(high_load_lines) > 0:
        print(f"[注意] 重载线路数量 (>80%): {len(high_load_lines)}")
    else:
        print("[通过] 所有线路运行在安全负载下")

    print("========================================")

def setup_env():
    """
    配置运行环境，将子模块的路径添加到 sys.path 中，
    以便可以导入小路网和电网的模块。
    """
    # 获取当前 main_system.py 所在的绝对路径
    current_dir = os.path.dirname(os.path.abspath(__file__))

    # 1. 定义小路网代码路径 (根据你的文件结构: 双网融合/小路网/data)
    road_code_path = os.path.join(current_dir, '小路网', 'data')

    # 2. 定义电网代码路径 (根据你的文件结构: 双网融合/电网)
    power_code_path = os.path.join(current_dir, '电网')

    # 将路径加入 sys.path，如果已存在则不重复添加
    if road_code_path not in sys.path:
        sys.path.append(road_code_path)
    
    if power_code_path not in sys.path:
        sys.path.append(power_code_path)

    print(f"--- 环境配置完成 ---")
    print(f"小路网模块路径: {road_code_path}")
    print(f"电网模块路径: {power_code_path}")
    print("-" * 30)

    return current_dir

def main():
    # 1. 设置环境 (必须在导入模块之前执行)
    root_dir = setup_env()

    # 2. 延迟导入模块 (因为 setup_env 执行后 Python 才能找到它们)
    try:
        from network_manager import NetworkDataManager
        from power_manager import PowerGridSystem
        print("成功导入 NetworkDataManager 和 PowerGridSystem 模块。")
    except ImportError as e:
        print(f"导入模块失败: {e}")
        print("请检查文件夹结构是否正确，以及是否包含 __init__.py 文件 (如果需要)。")
        return

    print("\n========================================")
    print("      双网融合仿真系统启动      ")
    print("========================================")

    # -------------------------------------------------
    # 3. 初始化并运行【小路网】系统
    # -------------------------------------------------
    # 定义小路网数据路径 
    road_data_dir = os.path.join(root_dir, '小路网', 'data')
    
    print(f"\n>>> [小路网] 正在初始化，数据源: {road_data_dir}")
    try:
        road_system = NetworkDataManager(data_dir=road_data_dir)
        road_data = road_system.load_data()
        
        # 简单验证
        node_count = len(road_data.nodes) if road_data.nodes else 0
        edge_count = len(road_data.edges) if road_data.edges else 0
        print(f"    [小路网] 加载成功: 包含 {node_count} 个节点, {edge_count} 条边。")
        
        # 示例：获取一个节点信息看看
        # test_node_id = "J0" 
        # node = road_system.get_node_by_id(test_node_id)
        # if node:
        #     print(f"    [小路网] 测试节点 {test_node_id}: lat={node.lat}, lon={node.lon}")

    except Exception as e:
        print(f"!!! [小路网] 初始化失败: {e}")
        import traceback
        traceback.print_exc()

    # -------------------------------------------------
    # 4. 初始化并运行【电网】系统
    # -------------------------------------------------
    # 定义电网数据路径
    # 根据你的结构，数据在 '电网/panyu_data'
    power_data_dir = os.path.join(root_dir, '电网', 'panyu_data')

    print(f"\n>>> [电网] 正在初始化，数据源: {power_data_dir}")
    try:
        power_system = PowerGridSystem(data_dir=power_data_dir)
        
        # 构建电网拓扑
        power_system.build_network()
        
        # 运行潮流计算
        if power_system.is_built:
            power_system.run_power_flow()
            power_system.run_optimal_power_flow()
            
            # 获取 pandapower 网络对象，以便后续进行更深入的数据访问
            net = power_system.get_net()
            print(f"    [电网] 网络概要: {len(net.bus)} Buses, {len(net.line)} Lines, {len(net.load)} Loads")
            
    except Exception as e:
        print(f"!!! [电网] 运行失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()