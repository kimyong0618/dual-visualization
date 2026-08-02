#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
最优潮流(OPF)计算结果健康测试函数
用于验证最优潮流计算结果的正确性和合理性
"""

import pandas as pd
import pandapower as pp
import numpy as np

def test_opf_health(net, pf_net=None, test_name="最优潮流健康测试"):
    """
    测试最优潮流计算结果的健康状态

    Parameters:
    net: 经过OPF计算的pandapower网络对象
    pf_net: 可选，普通潮流计算结果，用于对比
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
        'metrics': {},
        'opf_success': False
    }

    try:
        # 1. 检查OPF是否成功运行
        if not hasattr(net, 'res_cost') or net.res_cost is None:
            test_results['errors'].append("最优潮流计算未运行或失败")
            test_results['passed'] = False
            return test_results

        test_results['opf_success'] = True
        print("[OK] 最优潮流计算状态检查...")

        # 2. 检查目标函数值
        if hasattr(net, 'res_cost') and net.res_cost is not None:
            total_cost = net.res_cost
            test_results['metrics']['total_cost'] = total_cost

            # 检查成本是否为正数且合理
            if total_cost <= 0:
                test_results['errors'].append(f"总成本异常: {total_cost} (应为正数)")
                test_results['passed'] = False
            elif total_cost > 1e9:  # 假设10亿是合理上限
                test_results['warnings'].append(f"总成本过高: {total_cost:.2f}")
            else:
                print(f"[OK] 目标函数值正常: {total_cost:.2f}")
        else:
            test_results['warnings'].append("无成本结果数据")

        # 3. 检查发电机调度结果
        if hasattr(net, 'res_gen') and len(net.res_gen) > 0:
            gen_power = net.res_gen['p_mw']
            total_gen_opf = gen_power.sum()

            # 检查发电总量是否合理
            if hasattr(net, 'res_load') and len(net.res_load) > 0:
                total_load = net.res_load['p_mw'].sum()
                gen_load_ratio = total_gen_opf / total_load if total_load > 0 else 0

                if gen_load_ratio < 0.8 or gen_load_ratio > 1.2:
                    test_results['warnings'].append(f"发电负荷比例异常: {gen_load_ratio:.3f} (正常范围0.8-1.2)")
                else:
                    print(f"[OK] 发电负荷比例正常: {gen_load_ratio:.3f}")
            else:
                test_results['warnings'].append("无负荷数据，无法检查发电负荷平衡")

            # 检查发电机出力是否在约束范围内
            gen_violations = []
            for idx, gen_row in net.gen.iterrows():
                if idx in net.res_gen.index:
                    actual_p = net.res_gen.at[idx, 'p_mw']
                    min_p = gen_row['min_p_mw']
                    max_p = gen_row['max_p_mw']

                    if actual_p < min_p - 1e-3:  # 允许小误差
                        gen_violations.append(f"发电机{idx}: P={actual_p:.2f} < min={min_p:.2f}")
                    elif actual_p > max_p + 1e-3:
                        gen_violations.append(f"发电机{idx}: P={actual_p:.2f} > max={max_p:.2f}")

            if gen_violations:
                test_results['errors'].append(f"发电机约束违反 ({len(gen_violations)} 个):")
                test_results['errors'].extend(gen_violations[:5])  # 只显示前5个
                test_results['passed'] = False
            else:
                print("[OK] 所有发电机出力在约束范围内")

            # 检查发电机成本合理性
            if hasattr(net, 'poly_cost') and len(net.poly_cost) > 0:
                gen_costs = []
                for idx, cost_row in net.poly_cost.iterrows():
                    if cost_row['et'] == 'gen' and cost_row['element'] in net.res_gen.index:
                        gen_idx = cost_row['element']
                        power = net.res_gen.at[gen_idx, 'p_mw']
                        # 简单线性成本计算
                        cost = cost_row['cp1_eur_per_mw'] * power if power > 0 else 0
                        gen_costs.append(cost)

                if gen_costs:
                    total_gen_cost = sum(gen_costs)
                    test_results['metrics']['total_gen_cost'] = total_gen_cost
                    print(f"[OK] 发电成本计算正常: {total_gen_cost:.2f}")
        else:
            test_results['warnings'].append("无发电机结果数据")

        # 4. 检查线路约束
        if hasattr(net, 'res_line') and len(net.res_line) > 0:
            line_loading = net.res_line['loading_percent']
            overloaded_lines = (line_loading > 100).sum()
            critical_lines = (line_loading > 95).sum()

            test_results['metrics']['max_line_loading_opf'] = line_loading.max()
            test_results['metrics']['overloaded_lines_opf'] = overloaded_lines

            if overloaded_lines > 0:
                test_results['errors'].append(f"OPF结果仍有线路过载: {overloaded_lines} 条线路 >100%")
                test_results['passed'] = False
            elif critical_lines > 0:
                test_results['warnings'].append(f"临界线路负载: {critical_lines} 条线路 >95%")
            else:
                print("[OK] 所有线路负载在安全范围内")

            # 与普通潮流对比（如果提供）
            if pf_net is not None and hasattr(pf_net, 'res_line'):
                pf_loading = pf_net.res_line['loading_percent']
                opf_loading = net.res_line['loading_percent']

                # 检查OPF是否改善了过载情况
                pf_overload = (pf_loading > 100).sum()
                opf_overload = (opf_loading > 100).sum()

                if pf_overload > opf_overload:
                    improvement = pf_overload - opf_overload
                    print(f"[OK] OPF改善了线路过载: 减少了 {improvement} 条过载线路")
                elif opf_overload > pf_overload:
                    worsening = opf_overload - pf_overload
                    test_results['warnings'].append(f"OPF恶化了线路过载: 增加了 {worsening} 条过载线路")
        else:
            test_results['warnings'].append("无线路结果数据")

        # 5. 检查电压约束
        if hasattr(net, 'res_bus') and len(net.res_bus) > 0:
            vm_pu = net.res_bus['vm_pu']
            low_voltage = (vm_pu < 0.95).sum()
            high_voltage = (vm_pu > 1.05).sum()

            test_results['metrics']['min_voltage_opf'] = vm_pu.min()
            test_results['metrics']['max_voltage_opf'] = vm_pu.max()

            if low_voltage > 0 or high_voltage > 0:
                test_results['warnings'].append(f"电压约束违反: {low_voltage} 个低压, {high_voltage} 个高压")
            else:
                print("[OK] 所有母线电压在约束范围内")

            # 与普通潮流对比
            if pf_net is not None and hasattr(pf_net, 'res_bus'):
                pf_voltage_range = pf_net.res_bus['vm_pu'].max() - pf_net.res_bus['vm_pu'].min()
                opf_voltage_range = vm_pu.max() - vm_pu.min()

                if opf_voltage_range < pf_voltage_range * 1.1:  # 允许10%误差
                    print("[OK] OPF电压控制良好")
                else:
                    test_results['warnings'].append("OPF电压控制可能存在问题")
        else:
            test_results['warnings'].append("无母线电压结果数据")

        # 6. 检查变压器约束
        if hasattr(net, 'res_trafo') and len(net.res_trafo) > 0:
            trafo_loading = net.res_trafo['loading_percent']
            overloaded_trafos = (trafo_loading > 100).sum()

            test_results['metrics']['max_trafo_loading_opf'] = trafo_loading.max()
            test_results['metrics']['overloaded_trafos_opf'] = overloaded_trafos

            if overloaded_trafos > 0:
                test_results['errors'].append(f"OPF结果仍有变压器过载: {overloaded_trafos} 台变压器 >100%")
                test_results['passed'] = False
            else:
                print("[OK] 所有变压器负载在安全范围内")
        else:
            test_results['warnings'].append("无变压器结果数据")

        # 7. 检查外部电网
        if hasattr(net, 'res_ext_grid') and len(net.res_ext_grid) > 0:
            ext_power = net.res_ext_grid['p_mw'].iloc[0] if len(net.res_ext_grid) > 0 else 0
            test_results['metrics']['ext_grid_power_opf'] = ext_power

            # 检查外部电网是否在合理范围内
            if abs(ext_power) > 10000:  # 10GW阈值
                test_results['warnings'].append(f"外部电网功率异常: {ext_power:.1f} MW")
            else:
                print(f"[OK] 外部电网功率正常: {ext_power:.1f} MW")
        else:
            test_results['warnings'].append("无外部电网结果数据")

        # 8. 检查收敛信息（如果可用）
        if hasattr(net, 'opf_result') and net.opf_result is not None:
            opf_result = net.opf_result
            if hasattr(opf_result, 'success'):
                if not opf_result.success:
                    test_results['errors'].append("OPF求解器报告未成功收敛")
                    test_results['passed'] = False
                else:
                    print("[OK] OPF求解器成功收敛")

            if hasattr(opf_result, 'status'):
                status = opf_result.status
                test_results['metrics']['opf_status'] = str(status)
                if status != 'optimal':
                    test_results['warnings'].append(f"OPF状态: {status} (非最优解)")

        # 9. 效率分析：与普通潮流对比
        if pf_net is not None:
            print("\n[对比分析] OPF vs 普通潮流:")

            # 发电成本对比
            if 'total_cost' in test_results['metrics'] and hasattr(pf_net, 'res_gen'):
                # 估算PF的成本（使用边际成本）
                pf_cost_est = 0
                if hasattr(pf_net, 'poly_cost') and len(pf_net.poly_cost) > 0:
                    for idx, cost_row in pf_net.poly_cost.iterrows():
                        if cost_row['et'] == 'gen' and cost_row['element'] in pf_net.res_gen.index:
                            power = pf_net.res_gen.at[cost_row['element'], 'p_mw']
                            pf_cost_est += cost_row['cp1_eur_per_mw'] * power if power > 0 else 0

                opf_cost = test_results['metrics']['total_cost']
                if pf_cost_est > 0:
                    cost_saving = (pf_cost_est - opf_cost) / pf_cost_est * 100
                    if cost_saving > 0:
                        print(f"[OK] OPF降低成本: {cost_saving:.1f}%")
                    elif cost_saving < -10:  # 成本增加超过10%
                        test_results['warnings'].append(f"OPF增加成本: {abs(cost_saving):.1f}%")
                    else:
                        print(f"[OK] 成本变化在合理范围内: {cost_saving:.1f}%")
    except Exception as e:
        test_results['errors'].append(f"OPF测试过程中发生错误: {str(e)}")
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
            if 'cost' in key.lower():
                print(f"  - {key}: {value:.2f}")
            elif 'loading' in key or 'voltage' in key:
                print(f"  - {key}: {value:.3f}")
            else:
                print(f"  - {key}: {value:.1f}")
        else:
            print(f"  - {key}: {value}")

    print(f"{'='*88}")

    return test_results

def compare_opf_with_pf(net_opf, net_pf, test_name="OPF vs PF 对比测试"):
    """
    专门对比OPF和普通潮流的结果

    Parameters:
    net_opf: OPF计算结果网络
    net_pf: 普通潮流计算结果网络
    test_name: 测试名称

    Returns:
    dict: 对比测试结果
    """
    print(f"\n{'='*60}")
    print(f"{test_name}")
    print(f"{'='*60}")

    results = {
        'opf_better': True,
        'improvements': [],
        'worsenings': [],
        'metrics': {}
    }

    # 比较线路负载
    if hasattr(net_opf, 'res_line') and hasattr(net_pf, 'res_line'):
        opf_loading = net_opf.res_line['loading_percent']
        pf_loading = net_pf.res_line['loading_percent']

        opf_overload = (opf_loading > 100).sum()
        pf_overload = (pf_loading > 100).sum()

        results['metrics']['opf_line_overload'] = opf_overload
        results['metrics']['pf_line_overload'] = pf_overload

        if opf_overload < pf_overload:
            improvement = pf_overload - opf_overload
            results['improvements'].append(f"减少线路过载: {improvement} 条")
        elif opf_overload > pf_overload:
            worsening = opf_overload - pf_overload
            results['worsenings'].append(f"增加线路过载: {worsening} 条")
            results['opf_better'] = False

    # 比较电压质量
    if hasattr(net_opf, 'res_bus') and hasattr(net_pf, 'res_bus'):
        opf_voltage = net_opf.res_bus['vm_pu']
        pf_voltage = net_pf.res_bus['vm_pu']

        opf_violations = ((opf_voltage < 0.95) | (opf_voltage > 1.05)).sum()
        pf_violations = ((pf_voltage < 0.95) | (pf_voltage > 1.05)).sum()

        results['metrics']['opf_voltage_violations'] = opf_violations
        results['metrics']['pf_voltage_violations'] = pf_violations

        if opf_violations < pf_violations:
            improvement = pf_violations - opf_violations
            results['improvements'].append(f"改善电压质量: 减少 {improvement} 个电压违反")
        elif opf_violations > pf_violations:
            worsening = opf_violations - pf_violations
            results['worsenings'].append(f"恶化电压质量: 增加 {worsening} 个电压违反")
            results['opf_better'] = False

    # 比较发电成本
    opf_cost = getattr(net_opf, 'res_cost', None)
    pf_cost_est = 0

    if hasattr(net_pf, 'poly_cost') and len(net_pf.poly_cost) > 0:
        for idx, cost_row in net_pf.poly_cost.iterrows():
            if cost_row['et'] == 'gen' and cost_row['element'] in net_pf.res_gen.index:
                power = net_pf.res_gen.at[cost_row['element'], 'p_mw']
                pf_cost_est += cost_row['cp1_eur_per_mw'] * power if power > 0 else 0

    if opf_cost is not None and pf_cost_est > 0:
        cost_saving = (pf_cost_est - opf_cost) / pf_cost_est * 100
        results['metrics']['cost_saving_percent'] = cost_saving

        if cost_saving > 0:
            results['improvements'].append(f"降低运营成本: {cost_saving:.1f}%")
        else:
            results['worsenings'].append(f"增加运营成本: {abs(cost_saving):.1f}%")

    # 输出结果
    print("对比结果:")
    if results['opf_better']:
        print("[PASS] OPF结果优于普通潮流")
    else:
        print("[FAIL] OPF结果不如普通潮流")

    if results['improvements']:
        print(f"\n[IMPROVEMENTS] 改善 ({len(results['improvements'])} 项):")
        for imp in results['improvements']:
            print(f"  + {imp}")

    if results['worsenings']:
        print(f"\n[WORSENINGS] 恶化 ({len(results['worsenings'])} 项):")
        for wor in results['worsenings']:
            print(f"  - {wor}")

    print(f"\n[METRICS] 对比指标:")
    for key, value in results['metrics'].items():
        if isinstance(value, float):
            print(f"  - {key}: {value:.2f}")
        else:
            print(f"  - {key}: {value}")

    return results

def run_opf_test_example():
    """
    运行OPF测试的示例
    """
    import pandapower.networks as pn

    print("=== OPF测试示例 ===")

    # 加载IEEE 118测试系统
    net = pn.case118()

    # 1. 先运行普通潮流
    print("运行普通潮流计算...")
    pp.runpp(net, suppress_warnings=True)
    net_pf = net.copy()  # 保存PF结果

    # 2. 运行最优潮流
    print("运行最优潮流计算...")
    try:
        pp.runopp(net, verbose=False)
        print("OPF计算成功")

        # 3. 测试OPF结果
        opf_results = test_opf_health(net, net_pf, "IEEE 118 OPF测试")

        # 4. 详细对比
        compare_results = compare_opf_with_pf(net, net_pf, "IEEE 118 OPF vs PF")

        return opf_results, compare_results

    except Exception as e:
        print(f"OPF计算失败: {e}")
        return None, None

if __name__ == "__main__":
    # 运行示例测试
    run_opf_test_example()
