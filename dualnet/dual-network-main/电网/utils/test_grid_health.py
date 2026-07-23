#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
电网健康测试函数
用于检查潮流计算结果是否正常
"""

import pandas as pd
import pandapower as pp
import numpy as np

def test_grid_health(net, test_name="电网健康测试"):
    """
    测试电网潮流计算结果的健康状态

    Parameters:
    net: pandapower网络对象
    test_name: 测试名称

    Returns:
    dict: 包含所有测试结果的字典
    """
    print(f"\n{'='*60}")
    print(f"{test_name}")
    print(f"{'='*60}")

    test_results = {
        'test_name': test_name,
        'passed': True,
        'warnings': [],
        'errors': [],
        'metrics': {}
    }

    try:
        # 1. 检查潮流计算是否成功运行
        if not hasattr(net, 'res_bus') or len(net.res_bus) == 0:
            test_results['errors'].append("潮流计算未运行或失败")
            test_results['passed'] = False
            return test_results

        print("[OK] 潮流计算状态检查...")

        # 2. 检查线路负载率
        if hasattr(net, 'res_line') and len(net.res_line) > 0:
            loading_percent = net.res_line['loading_percent']
            max_loading = loading_percent.max()
            overloaded_lines = (loading_percent > 100).sum()
            high_load_lines = (loading_percent > 80).sum()

            test_results['metrics']['max_line_loading'] = max_loading
            test_results['metrics']['overloaded_lines'] = overloaded_lines
            test_results['metrics']['high_load_lines'] = high_load_lines

            if max_loading > 150:
                test_results['errors'].append(f"线路负载率过高: {max_loading:.1f}% (>150%)")
                test_results['passed'] = False
            elif max_loading > 100:
                test_results['warnings'].append(f"线路过载: {max_loading:.1f}% (>100%)")
            elif max_loading > 80:
                test_results['warnings'].append(f"线路高负载: {max_loading:.1f}% (>80%)")
            else:
                print(f"[OK] 线路负载正常: 最大 {max_loading:.1f}%")
        else:
            test_results['warnings'].append("无线路结果数据")

        # 3. 检查母线电压
        if hasattr(net, 'res_bus') and len(net.res_bus) > 0:
            vm_pu = net.res_bus['vm_pu']
            min_voltage = vm_pu.min()
            max_voltage = vm_pu.max()
            low_voltage_count = (vm_pu < 0.95).sum()
            high_voltage_count = (vm_pu > 1.05).sum()

            test_results['metrics']['min_voltage'] = min_voltage
            test_results['metrics']['max_voltage'] = max_voltage
            test_results['metrics']['low_voltage_count'] = low_voltage_count
            test_results['metrics']['high_voltage_count'] = high_voltage_count

            if min_voltage < 0.85 or max_voltage > 1.15:
                test_results['errors'].append(f"电压超出安全范围: {min_voltage:.3f} - {max_voltage:.3f} pu")
                test_results['passed'] = False
            elif low_voltage_count > 0 or high_voltage_count > 0:
                test_results['warnings'].append(f"发现 {low_voltage_count} 个低压节点(<0.95pu), {high_voltage_count} 个高压节点(>1.05pu)")
            else:
                print(f"[OK] 电压正常: {min_voltage:.3f} - {max_voltage:.3f} pu")
        else:
            test_results['errors'].append("无母线电压结果数据")
            test_results['passed'] = False

        # 4. 检查发电机运行状态
        if hasattr(net, 'res_gen') and len(net.res_gen) > 0:
            gen_power = net.res_gen['p_mw']
            total_gen = gen_power.sum()
            min_gen = gen_power.min()
            max_gen = gen_power.max()

            test_results['metrics']['total_generation'] = total_gen
            test_results['metrics']['min_gen_power'] = min_gen
            test_results['metrics']['max_gen_power'] = max_gen

            # 检查发电机容量利用率
            high_usage_gens = []
            for idx, gen_row in net.gen.iterrows():
                if idx in net.res_gen.index:
                    capacity = gen_row['max_p_mw']
                    actual = net.res_gen.at[idx, 'p_mw']
                    if capacity > 0:
                        usage = actual / capacity * 100
                        if usage > 95:
                            high_usage_gens.append((idx, usage, actual, capacity))

            if high_usage_gens:
                test_results['warnings'].append(f"{len(high_usage_gens)} 台发电机容量利用率过高(>95%)")
                test_results['metrics']['high_usage_generators'] = len(high_usage_gens)

            print(f"[OK] 发电机运行正常: 总出力 {total_gen:.1f} MW")
        else:
            test_results['warnings'].append("无发电机结果数据")

        # 5. 检查负荷数据
        if hasattr(net, 'res_load') and len(net.res_load) > 0:
            load_power = net.res_load['p_mw']
            total_load = load_power.sum()

            test_results['metrics']['total_load'] = total_load

            print(f"[OK] 负荷数据正常: 总负荷 {total_load:.1f} MW")
        else:
            test_results['warnings'].append("无负荷结果数据")

        # 6. 检查系统功率平衡
        if 'total_generation' in test_results['metrics'] and 'total_load' in test_results['metrics']:
            total_gen = test_results['metrics']['total_generation']
            total_load = test_results['metrics']['total_load']

            # 计算系统损耗（近似）
            if hasattr(net, 'res_line') and len(net.res_line) > 0:
                line_losses = net.res_line['p_from_mw'].sum() - net.res_line['p_to_mw'].sum()
                system_balance = abs(total_gen - total_load - line_losses)
                test_results['metrics']['system_balance_error'] = system_balance
                test_results['metrics']['line_losses'] = line_losses

                if system_balance > max(total_gen, total_load) * 0.01:  # 1%误差容限
                    test_results['warnings'].append(f"系统功率不平衡: 误差 {system_balance:.1f} MW")
                else:
                    print(f"[OK] 系统功率平衡正常: 损耗 {line_losses:.1f} MW")
            else:
                balance_ratio = abs(total_gen - total_load) / max(total_gen, total_load)
                if balance_ratio > 0.05:  # 5%误差容限
                    test_results['warnings'].append(f"功率平衡偏差较大: {balance_ratio:.1%}")
                else:
                    print(f"[OK] 功率平衡正常: 偏差 {balance_ratio:.1%}")
                    test_results['metrics']['power_balance_ratio'] = balance_ratio

        # 7. 检查变压器负载
        if hasattr(net, 'res_trafo') and len(net.res_trafo) > 0:
            trafo_loading = net.res_trafo['loading_percent']
            max_trafo_loading = trafo_loading.max()
            overloaded_trafos = (trafo_loading > 100).sum()

            test_results['metrics']['max_trafo_loading'] = max_trafo_loading
            test_results['metrics']['overloaded_trafos'] = overloaded_trafos

            if max_trafo_loading > 150:
                test_results['errors'].append(f"变压器严重过载: {max_trafo_loading:.1f}% (>150%)")
                test_results['passed'] = False
            elif max_trafo_loading > 100:
                test_results['warnings'].append(f"变压器过载: {max_trafo_loading:.1f}% (>100%)")
            else:
                print(f"[OK] 变压器负载正常: 最大 {max_trafo_loading:.1f}%")
        else:
            test_results['warnings'].append("无变压器结果数据")

        # 8. 检查外部电网
        if hasattr(net, 'res_ext_grid') and len(net.res_ext_grid) > 0:
            ext_power = net.res_ext_grid['p_mw'].iloc[0] if len(net.res_ext_grid) > 0 else 0
            test_results['metrics']['external_grid_power'] = ext_power

            if abs(ext_power) > 10000:  # 假设10GW是合理的上限
                test_results['warnings'].append(f"外部电网功率异常: {ext_power:.1f} MW")
            else:
                print(f"[OK] 外部电网正常: 功率 {ext_power:.1f} MW")
        else:
            test_results['warnings'].append("无外部电网结果数据")

    except Exception as e:
        test_results['errors'].append(f"测试过程中发生错误: {str(e)}")
        test_results['passed'] = False

    # 输出测试总结
    print(f"\n{'='*40} 测试结果 {'='*40}")

    if test_results['passed']:
        print("[PASS] 总体测试结果: 通过")
    else:
        print("[FAIL] 总体测试结果: 失败")

    if test_results['errors']:
        print(f"\n[ERROR] 错误 ({len(test_results['errors'])} 个):")
        for error in test_results['errors']:
            print(f"  - {error}")

    if test_results['warnings']:
        print(f"\n[WARNING] 警告 ({len(test_results['warnings'])} 个):")
        for warning in test_results['warnings']:
            print(f"  - {warning}")

    print(f"\n[METRICS] 关键指标:")
    for key, value in test_results['metrics'].items():
        if isinstance(value, float):
            if 'loading' in key or 'voltage' in key:
                print(f"  - {key}: {value:.3f}")
            else:
                print(f"  - {key}: {value:.1f}")
        else:
            print(f"  - {key}: {value}")

    print(f"{'='*88}")

    return test_results

def test_panyu_grid():
    """
    专门测试番禺电网的函数
    调用现有的电网构建代码并进行测试
    """
    # 这里可以调用现有的电网构建代码
    # 为了演示，我们先创建一个简单的测试

    print("请在你的主程序中调用此测试函数")
    print("例如:")
    print("from test_grid_health import test_grid_health")
    print("test_results = test_grid_health(net, '番禺电网测试')")
    print("")
    print("注意：确保在pandapower_env环境下运行")
    print("激活环境: conda activate pandapower_env")
    print("运行程序: python your_grid_file.py")

def run_quick_test():
    """
    快速测试函数 - 直接运行一个简单的电网测试
    """
    import pandapower.networks as pn

    # 使用IEEE 118作为测试案例
    print("正在测试IEEE 118测试系统...")
    net = pn.case118()

    try:
        pp.runpp(net, suppress_warnings=True)
        results = test_grid_health(net, "IEEE 118 快速测试")
        return results
    except Exception as e:
        print(f"IEEE 118测试失败: {e}")
        return None

if __name__ == "__main__":
    # 运行快速测试
    run_quick_test()
