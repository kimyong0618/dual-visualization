import pandapower as pp
from utils.gen_utils import *
from utils.bus_utils import *
from utils.line_utis import *
from utils.load_utils import *
from utils.shunt_utils import *
from utils.net_utils import *
from utils.test_grid_health import test_grid_health
from utils.test_opf_health import test_opf_health, compare_opf_with_pf

class PowerGridSystem:
    def __init__(self, data_dir="panyu_data", net_name="Panyu 110kV Equivalent Grid"):
        """
        初始化电网系统
        :param data_dir: 数据文件所在的目录 (默认 panyu_data)
        :param net_name: 电网名称
        """
        self.data_dir = data_dir
        self.net_name = net_name
        self.net = None
        self.bus_map = {}
        self.is_built = False

        # 存储测试结果
        self.pf_results = None  # 普通潮流计算结果
        self.opf_results = None  # 最优潮流计算结果
        self.health_test_results = None  # 健康测试结果
        self.opf_test_results = None  # OPF测试结果

    def build_network(self):
        """
        读取CSV文件并构建电网拓扑
        """
        print(f"--- [POWER] building grid: {self.net_name} ---")
        try:
            # 1. 创建空网
            self.net = pp.create_empty_network(name=self.net_name)
            
            # 2. 构建节点 (Buses)
            print("--- [POWER] creating buses ---")
            bus_csv = f"{self.data_dir}/buses.csv"
            self.bus_map = creat_buses_from_csv(self.net, bus_csv)
            
            # 3. 构建线路 (Lines)
            print("--- [POWER] creating lines ---")
            line_csv = f"{self.data_dir}/line.csv"
            create_lines_from_csv(self.net, line_csv)
            
            # 4. 构建负荷 (Loads)
            print("--- [POWER] creating loads ---")
            load_csv = f"{self.data_dir}/loads.csv"
            create_loads_from_csv(self.net, load_csv, self.bus_map)
            
            # 5. 构建发电机 (Gens)
            print("--- [POWER] creating generators ---")
            gen_csv = f"{self.data_dir}/gens.csv"
            create_gens_from_csv(self.net, gen_csv)
            
            # 6. 构建外部电网 (External Grid)
            print("--- [POWER] creating external grid ---")
            # 注意：这里的ID如果是固定的，可以保留；如果是动态的，建议参数化
            create_ext(self.net, source_bus_hv_id=150, dist_bus_lv_id=149, bus_map=self.bus_map)
            
            # 7. 构建电容/并联元件 (Shunts)
            print("--- [POWER] creating shunts ---")
            shunt_csv = f"{self.data_dir}/shunts.csv"
            creat_shunts_from_csv(self.net, shunt_csv)

            # 诊断网络
            pp.diagnostic(self.net)
            self.is_built = True
            print("--- [POWER] grid build complete ---")

        except FileNotFoundError as e:
            print(f"!!! [POWER ERROR] file not found: {e}")
            raise e
        except Exception as e:
            print(f"!!! [POWER ERROR] build failed: {e}")
            raise e

    def run_power_flow(self):
        """
        执行潮流计算
        """
        if not self.is_built:
            print("[WARN] grid is not built; call build_network() first")
            return

        print("--- [POWER] running power flow (PF) ---")
        try:
            calculate_pf(self.net)
            # 保存PF结果副本用于后续对比
            self.pf_results = self.net.copy()
            print("--- [POWER] PF complete; results saved ---")
        except Exception as e:
            print(f"!!! [POWER ERROR] PF failed: {e}")

    def run_optimal_power_flow(self):
        """
        执行最优潮流计算
        """
        if not self.is_built:
            print("[WARN] grid is not built; call build_network() first")
            return

        print("--- [POWER] running optimal power flow (OPF) ---")
        try:
            calculate_opf(self.net)
            print("--- [POWER] OPF complete ---")
        except Exception as e:
            print(f"!!! [POWER ERROR] OPF failed: {e}")

    def get_net(self):
        """获取 pandapower 网络对象"""
        return self.net

    def find_nearest_bus(self, location):
        """
        根据经纬度坐标找到最近的母线节点

        参数:
            location: list 或 tuple，经纬度坐标 [longitude, latitude]
                     例如: [113.29, 23.1]

        返回:
            int: 最近的母线节点ID (bus index)

        示例:
            nearest_bus = grid_system.find_nearest_bus([113.29, 23.1])
            print(f"nearest bus: {nearest_bus}")
        """
        if not self.is_built:
            print("[WARN] grid is not built; call build_network() first")
            return None

        return find_nearest_bus(self.net, location)

    def test_grid_health(self, test_name="grid health test"):
        """
        测试电网潮流计算结果的健康状态
        调用 utils.test_grid_health 中的函数
        """
        if not self.is_built:
            print("[WARN] grid is not built; call build_network() first")
            return None

        # 调用utils中的测试函数
        results = test_grid_health(self.net, test_name)
        self.health_test_results = results
        return results

    def test_opf_health(self, test_name="OPF health test"):
        """
        测试最优潮流计算结果的健康状态
        调用 utils.test_opf_health 中的函数
        """
        if not self.is_built:
            print("[WARN] grid is not built; call build_network() first")
            return None

        # 调用utils中的OPF测试函数
        results = test_opf_health(self.net, self.pf_results, test_name)
        self.opf_test_results = results
        return results

    def compare_opf_with_pf(self, test_name="OPF vs PF comparison"):
        """
        专门对比OPF和普通潮流的结果
        调用 utils.test_opf_health 中的函数
        """
        if not self.is_built or self.pf_results is None:
            print("[WARN] run PF and OPF before comparison")
            return None

        # 调用utils中的对比函数
        results = compare_opf_with_pf(self.net, self.pf_results, test_name)
        return results

    def run_comprehensive_analysis(self):
        """
        运行完整的电网分析流程：构建 -> PF -> OPF -> 测试对比
        """
        if not self.is_built:
            print("building grid...")
            self.build_network()
            if not self.is_built:
                print("grid build failed; cannot continue")
                return None

        print("\n" + "="*80)
        print("starting comprehensive grid analysis")
        print("="*80)

        # 1. 运行普通潮流
        print("\n1. running PF")
        self.run_power_flow()

        # 保存PF结果
        if hasattr(self.net, 'res_bus') and len(self.net.res_bus) > 0:
            self.pf_results = self.net.copy()
            print("PF results saved")
        else:
            print("PF failed")
            return None

        # 2. 运行电网健康测试
        print("\n2. grid health check")
        health_results = self.test_grid_health("PF health check")

        # 3. 运行最优潮流
        print("\n3. running OPF")
        self.run_optimal_power_flow()

        # 检查OPF是否成功
        if not hasattr(self.net, 'res_cost') or self.net.res_cost is None:
            print("OPF failed; cannot continue")
            return {
                'health_results': health_results,
                'opf_results': None,
                'compare_results': None,
                'error': 'OPF calculation failed'
            }

        # 4. 运行OPF健康测试
        print("\n4. OPF health check")
        opf_results = self.test_opf_health("OPF health check")

        # 5. 对比分析
        print("\n5. OPF vs PF comparison")
        compare_results = self.compare_opf_with_pf("comprehensive comparison")

        # 6. 输出综合报告
        print("\n" + "="*80)
        print("comprehensive analysis report")
        print("="*80)

        print("PF:")
        if hasattr(health_results, 'get') and health_results.get('passed', False):
            print("  health check passed")
        else:
            print("  issues found")

        print("OPF:")
        if hasattr(opf_results, 'get') and opf_results.get('passed', False):
            print("  health check passed")
        else:
            print("  issues found")

        print("optimization effect:")
        if hasattr(compare_results, 'get') and compare_results.get('opf_better', False):
            print("  OPF improves on PF")
        else:
            print("  OPF improvement is limited")

        # 显示关键指标对比
        if hasattr(opf_results, 'get') and 'total_cost' in opf_results.get('metrics', {}):
            cost = opf_results['metrics']['total_cost']
            print(f"  total cost: {cost:.2f}")

        if hasattr(compare_results, 'get') and 'cost_saving_percent' in compare_results.get('metrics', {}):
            saving = compare_results['metrics']['cost_saving_percent']
            if saving > 0:
                print(f"  cost saving: {saving:.1f}%")
            else:
                print(f"  cost increase: {abs(saving):.1f}%")
        # 统计测试通过情况
        tests_passed = 0
        total_tests = 3

        if hasattr(health_results, 'get') and health_results.get('passed', False):
            tests_passed += 1

        if hasattr(opf_results, 'get') and opf_results.get('passed', False):
            tests_passed += 1

        if hasattr(compare_results, 'get') and compare_results.get('opf_better', False):
            tests_passed += 1

        print(f"\noverall result: {tests_passed}/{total_tests} tests passed")

        if tests_passed == total_tests:
            print(" all tests passed; grid system is normal.")
        elif tests_passed >= 2:
            print(" most tests passed; grid system is mostly normal.")
        else:
            print(" multiple tests failed; check grid configuration.")

        print("\ncomprehensive analysis complete")
        print("="*80)

        return {
            'health_results': health_results,
            'opf_results': opf_results,
            'compare_results': compare_results
        }



if __name__ == "__main__":
    print("=== PowerGridSystem comprehensive analysis ===\n")

    # 创建电网系统实例
    grid_system = PowerGridSystem()

    try:
        # 运行综合分析
        results = grid_system.run_comprehensive_analysis()

        if results:
            print("\n" + "="*60)
            print("analysis complete; results are saved on the instance:")
            print("- grid_system.pf_test_results: PF health results")
            print("- grid_system.opf_test_results: OPF health results")
            print("- grid_system.opf_compare_results: OPF comparison results")
            print("- grid_system.pf_results: PF results")
            print("="*60)

            # 打印简要总结
            health_passed = results.get('health_results', {}).get('passed', False)
            opf_passed = results.get('opf_results', {}).get('passed', False)
            compare_better = results.get('compare_results', {}).get('opf_better', False)

            print(f"\nquick summary:")
            print(f"  PF test: {'[PASS]' if health_passed else '[FAIL]'}")
            print(f"  OPF test: {'[PASS]' if opf_passed else '[FAIL]'}")
            print(f"  optimization effect: {'[GOOD]' if compare_better else '[LIMITED]'}")

        else:
            print("[ERROR] analysis failed; check configuration and data")

    except KeyboardInterrupt:
        print("\n[INTERRUPT] user interrupted analysis")
    except Exception as e:
        print(f"[ERROR] analysis failed: {e}")
        import traceback
        traceback.print_exc()
