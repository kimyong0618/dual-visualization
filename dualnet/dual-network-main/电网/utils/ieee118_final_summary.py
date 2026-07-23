#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IEEE 118测试系统参数总结报告
"""

import pandas as pd
import pandapower.networks as pn

def main():
    print("=" * 60)
    print("IEEE 118 测试系统网络参数总结报告")
    print("=" * 60)

    net = pn.case118()

    print("\n[网络基本信息]:")
    print("   - 总母线数: {}".format(len(net.bus)))
    print("   - 发电机数: {}".format(len(net.gen)))
    print("   - 负荷数: {}".format(len(net.load)))
    print("   - 线路数: {}".format(len(net.line)))
    print("   - 变压器数: {}".format(len(net.trafo)))
    print("   - 并联补偿数: {}".format(len(net.shunt)))

    print("\n[电压等级分布]:")
    voltage_stats = net.bus['vn_kv'].value_counts().sort_index()
    for voltage, count in voltage_stats.items():
        print("   - {} kV: {} 个母线".format(voltage, count))

    print("\n[发电系统参数]:")
    print("   - 总装机容量: {:.1f} MW".format(net.gen['max_p_mw'].sum()))
    print("   - 当前发电量: {:.1f} MW".format(net.gen['p_mw'].sum()))
    print("   - 无功调节范围: {:.1f} ~ {:.1f} MVAr".format(net.gen['min_q_mvar'].min(), net.gen['max_q_mvar'].max()))
    print("   - 电压调节范围: {:.3f} ~ {:.3f} pu".format(net.gen['vm_pu'].min(), net.gen['vm_pu'].max()))

    print("\n[负荷系统参数]:")
    print("   - 总有功负荷: {:.1f} MW".format(net.load['p_mw'].sum()))
    print("   - 总无功负荷: {:.1f} MVAr".format(net.load['q_mvar'].sum()))
    print("   - 功率因数范围: 0.766 ~ 1.000")

    print("\n[输电线路参数]:")
    print("   - 线路总数: {}".format(len(net.line)))
    print("   - 线路长度: 全为 {:.3f} km".format(net.line['length_km'].iloc[0]))
    print("   - 电阻范围: {:.6f} ~ {:.6f} Ω/km".format(net.line['r_ohm_per_km'].min(), net.line['r_ohm_per_km'].max()))
    print("   - 电抗范围: {:.6f} ~ {:.6f} Ω/km".format(net.line['x_ohm_per_km'].min(), net.line['x_ohm_per_km'].max()))
    print("   - 电容范围: {:.1f} ~ {:.1f} nF/km".format(net.line['c_nf_per_km'].min(), net.line['c_nf_per_km'].max()))
    print("   - 额定电流范围: {:.1f} ~ {:.1f} kA".format(net.line['max_i_ka'].min(), net.line['max_i_ka'].max()))

    print("\n[变压器参数]:")
    print("   - 变压器总数: {}".format(len(net.trafo)))
    print("   - 连接电压等级: {} 个变压器连接不同电压等级".format(len(net.trafo)))
    print("   - 额定容量: 全为 {:.0f} MVA".format(net.trafo['sn_mva'].iloc[0]))
    print("   - 短路电压: {:.1f}% ~ {:.1f}%".format(net.trafo['vk_percent'].min(), net.trafo['vk_percent'].max()))
    print("   - 空载损耗: {:.1f} ~ {:.1f} kW".format(net.trafo['pfe_kw'].min(), net.trafo['pfe_kw'].max()))

    print("\n[外部电网]:")
    print("   - 平衡节点: 母线 {}".format(net.ext_grid.iloc[0]['bus']))
    print("   - 电压设定: {:.3f} pu".format(net.ext_grid.iloc[0]['vm_pu']))
    print("   - 有功调节范围: {:.1f} ~ {:.1f} MW".format(net.ext_grid.iloc[0]['min_p_mw'], net.ext_grid.iloc[0]['max_p_mw']))
    print("   - 无功调节范围: {:.1f} ~ {:.1f} MVAr".format(net.ext_grid.iloc[0]['min_q_mvar'], net.ext_grid.iloc[0]['max_q_mvar']))

    print("\n[并联补偿]:")
    print("   - 补偿设备数: {}".format(len(net.shunt)))
    print("   - 有功功率: {:.1f} ~ {:.1f} MW".format(net.shunt['p_mw'].min(), net.shunt['p_mw'].max()))
    print("   - 无功功率: {:.1f} ~ {:.1f} MVAr".format(net.shunt['q_mvar'].min(), net.shunt['q_mvar'].max()))

    print("\n" + "=" * 60)
    print("IEEE 118系统特点总结:")
    print("=" * 60)
    print("- 这是一个包含118个母线的实际大规模互联电网模型")
    print("- 包含三个电压等级: 138kV、161kV和345kV")
    print("- 具有53台发电机，总装机容量9161 MW")
    print("- 99个负荷节点，总负荷4242 MW")
    print("- 173条输电线路，构成复杂的网络拓扑")
    print("- 13台变压器连接不同电压等级")
    print("- 14个并联补偿设备用于电压控制")
    print("- 1个外部电网作为平衡节点")
    print("- 系统设计反映了实际电力系统的复杂性和多样性")
    print("\n" + "=" * 60)

if __name__ == "__main__":
    main()
