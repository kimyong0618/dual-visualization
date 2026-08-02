"""基于 SimPy 的离散事件仿真引擎。"""

import json
import numpy as np
from simpy import Environment
from simpy.core import StopSimulation, EmptySchedule
from typing import Callable
from queue import Queue
from .Agent import Agent
from .Network import NodeFreeFlowNet


class ODsContainer(object):
    """OD 对容器。

    用于记录系统中出现过的 OD 对，并支持随机抽样。
    agent 完成一轮任务后，会从这里再次抽样新的 OD。
    """
    def __init__(self):
        self._d = dict()
        self._li = list()

    def add(self, item) -> int:
        """登记一个 OD 对，并返回其出现次数。"""
        if item not in self._d:
            self._d[item] = 0
            self._li.append(item)
        else:
            self._d[item] += 1
        return self._d[item]

    def sample(self):
        """随机采样一个已登记过的 OD 对。"""
        od = self._li[np.random.randint(len(self._li))]
        self._d[od] += 1
        return od


class BaseFlowSimulator(Environment):
    """交通流仿真基类。"""
    def __init__(self, flow_net):
        super(BaseFlowSimulator, self).__init__()
        # 图在 compile 后会为每条边和每个节点绑定 SimPy 资源。
        self.graph = flow_net
        self.graph.compile(self)

        self._seed = 666

        # `next_to_go` 是当前使用的路由规则函数。
        self.next_to_go: Callable = None
        self.agents = []

        self.OD_pairs = ODsContainer()

        # 在一次评估期间成功完成任务并被重置的 agent 数量。
        self.reset_agents_num = 0

        self.simulation_history = []

        # ---- 新增：拥堵监测统计 ----
        self.congestion_sample_interval = 1         # 采样间隔（仿真时间单位）
        self.congestion_threshold = 0.8             # 拥堵阈值

        self.occupancy_ratio_sum = 0.0              # 所有采样时刻的平均占用率之和
        self.occupancy_sample_count = 0             # 采样次数
        self.max_edge_occupancy_ratio = 0.0         # 全程任意边的最大占用率
        self.congestion_edge_time = 0               # 拥堵边×时间的累计量
        self.congestion_total_time_any = 0  # 系统“任意边拥堵”的累计时长（按采样离散近似）

        # ---- 新增：城市级拥堵/归一化/超阈值面积 ----
        self.congestion_fraction_time_p1 = 0.0   # k(t)/|E| > 0.01 的累计时长
        self.congestion_fraction_time_p5 = 0.0   # k(t)/|E| > 0.05 的累计时长
        self.congestion_aot = 0.0                # sum_t Δt * sum_e max(0, ratio_e-θ)

        # 用于分母 |E|：只统计 cap>0 的边
        self._edge_count_valid = 0
        try:
            self._edge_count_valid = sum(
                1 for u, v in self.graph.get_edgelist()
                if self.graph.resource_btw(u, v).capacity > 0
            )
        except Exception:
            # 回退：至少给一个合理默认值，避免除零
            self._edge_count_valid = int(getattr(self.graph, "ecount", lambda: 0)())

        # 用于归一化的 T_total
        self._sim_end = 0.0

        # ---- 新增：旅行时间统计 ----
        self.total_travel_time = 0.0                # 完成任务的 agent 旅行时间累计

    def set_seed(self, seed: int):
        """设置评估随机种子。不在此处调用 np.random.seed，
        实际播种延迟到 evaluate_run 开始时执行。"""
        self._seed = seed

    def toJson(self, path):
        """导出图结构与仿真历史，方便可视化或调试。"""
        d = {'nodes': list(self.graph.nodes), 'edges': list(self.graph.edges), 'simulation': self.simulation_history}
        with open(path, 'w') as f:
            f.write(json.dumps(d))

    def add_history(self, u, v, opt):
        """追加一条仿真事件记录。"""
        self.simulation_history.append({
            'time': self.now,
            'u': int(u),
            'v': int(v),
            'opt': opt,
            'finished': self.reset_agents_num,
        })

    def _logs(self, u, v, change: int):
        """日志钩子。

        当前默认关闭详细日志；需要时可在这里恢复统计或可视化记录。
        """
        # self.graph.channel_number[u][v] += change
        # self.add_history(u, v, change)
        pass

    def add_agent(self, idx, start, dest, delay):
        """向系统中注入一个 agent，并启动其协程。"""
        self.agents.append(Agent(idx, start, dest))
        # 将仿真器引用挂到 agent 上，供规则读取电网特征缓存
        self.agents[-1]._sim = self
        self.OD_pairs.add((start, dest))
        self.process(self.agent_proc(self.agents[-1], delay=delay))

    def agent_proc(self, agent, delay=0):
        """agent 生命周期协程，由子类实现。"""
        raise NotImplementedError

    def delay_evaluate(self, delay):
        """延迟一定时间后清零评估计数器。"""
        yield self.timeout(delay)
        self.reset_agents_num = 0


    def monitor_congestion(self):
        """SimPy 进程：定期采样所有边的占用率，统计拥堵指标。"""
        while True:
            yield self.timeout(self.congestion_sample_interval)

            ratios = []
            any_congested = False  # ← 新增

            # 新增：拥堵边数量 k(t) 和 超阈值面积和
            congested_edge_count = 0
            excess_sum = 0.0

            for u, v in self.graph.get_edgelist():                       # igraph 边迭代
                try:
                    res = self.graph.resource_btw(u, v)
                except Exception:
                    continue
                cap = res.capacity
                if cap <= 0:
                    continue
                ratio = res.count / cap
                ratios.append(ratio)
                if ratio > self.max_edge_occupancy_ratio:
                    self.max_edge_occupancy_ratio = ratio
                if ratio > self.congestion_threshold:
                    self.congestion_edge_time += self.congestion_sample_interval
                    any_congested = True
                    congested_edge_count += 1
                    # 新增：AOT 超阈值面积项
                    excess_sum += (ratio - self.congestion_threshold)
            """
            for u, v, _ in self.graph.es:                       # igraph 边迭代
            """
            # 采样的“总拥堵时长”（离散近似）
            if any_congested:
                self.congestion_total_time_any += self.congestion_sample_interval


            # 新增：城市级分数 p1/p5
            if self._edge_count_valid > 0:
                frac = congested_edge_count / self._edge_count_valid
                if frac > 0.01:
                    self.congestion_fraction_time_p1 += self.congestion_sample_interval
                if frac > 0.05:
                    self.congestion_fraction_time_p5 += self.congestion_sample_interval

            # 新增：AOT
            # sum_t Δt * sum_e max(0, ratio_e-θ)
            self.congestion_aot += self.congestion_sample_interval * excess_sum
            

            if ratios:
                sample_avg = sum(ratios) / len(ratios)
                self.occupancy_ratio_sum += sample_avg
                self.occupancy_sample_count += 1


    def evaluate_run(self, rule: Callable, end):
        """在给定规则下运行仿真并返回完成任务数量。

        这是训练/评估阶段最常调用的接口。
        """
        reserve_state = np.random.get_state()
        np.random.seed(self._seed)
        self.next_to_go = rule
        self.process(self.delay_evaluate(0))
        self.process(self.monitor_congestion())          # ← 新增：启动拥堵监测进程
        log_time = 0
        try:
            while self.now < end:
                self.step()
            #     if log_time < self.now:
            #         log_time = self.now
            #         print(f"\rTime Now: [{self.now}] | Finished: [{self.reset_agents_num}]", end='')
            #         # print(self.graph.agents_counts())
            # print('')
        # except StopSimulation:
        #     pass
        except EmptySchedule:
            # deadlock by the damn routing
            pass
        np.random.set_state(reserve_state)
        return self.reset_agents_num
    
    def get_metrics(self) -> dict:
        """返回本次仿真的全量指标字典。"""
        completed = self.reset_agents_num
        total_agents = len(self.agents)
        served_trips_per_vehicle = completed / total_agents if total_agents > 0 else 0.0

        avg_travel_time = (
            self.total_travel_time / completed if completed > 0 else 0.0
        )
        avg_edge_occupancy_ratio = (
            self.occupancy_ratio_sum / self.occupancy_sample_count
            if self.occupancy_sample_count > 0 else 0.0
        )

        # 电网指标（BaseFlowSimulator 没有电网，CNSimulator 才有，用 getattr 安全读取）
        pf_count = getattr(self, 'power_flow_count', 0)
        overload = getattr(self, 'total_overload_count', 0)
        loading_sum = getattr(self, 'total_loading_sum', 0.0)
        max_loading = getattr(self, 'max_loading_ever', 0.0)
        avg_max_loading = loading_sum / pf_count if pf_count > 0 else 0.0

        v_viol_sum = getattr(self, 'voltage_violations_sum', 0.0)
        v_viol_cnt = getattr(self, 'voltage_violations_count', 0)
        v_viol_max = getattr(self, 'max_voltage_violations', 0.0)
        avg_voltage_violations = v_viol_sum / v_viol_cnt if v_viol_cnt > 0 else 0.0

        # ---- 新增：EV 充电负荷空间分布指标（安全读取，FlowSimulator/BaseFlowSimulator 无此字段时为0）----
        ev_hhi_sum   = getattr(self, 'ev_hhi_sum',       0.0)
        ev_hhi_count = getattr(self, 'ev_hhi_count',     0)
        ev_hhi_max   = getattr(self, 'ev_hhi_max',       0.0)
        ev_total_kw_sum = getattr(self, 'ev_total_kw_sum', 0.0)

        ev_hhi_avg = ev_hhi_sum / ev_hhi_count if ev_hhi_count > 0 else 0.0
        # ev_total_mw_avg：每次潮流时刻的平均 EV 总充电功率（便于横向对比）
        ev_total_kw_avg = ev_total_kw_sum / pf_count if pf_count > 0 else 0.0

        # ---- 新增：EV 负荷加权电网压力指标 ----
        ev_stress_sum   = getattr(self, 'ev_stress_sum', 0.0)
        ev_stress_count = getattr(self, 'ev_stress_count', 0)
        ev_stress_max   = getattr(self, 'ev_stress_max', 0.0)
        ev_stress_avg = ev_stress_sum / ev_stress_count if ev_stress_count > 0 else 0.0

        choice_total = int(getattr(self, 'station_choice_total', 0))
        choice_counts = getattr(self, 'station_choice_counter', {})
        choice_topk_str = ''

        if choice_counts:
            topk = sorted(
                choice_counts.items(),
                key=lambda kv: (-kv[1], kv[0])
            )[:getattr(self, 'station_choice_topk', 5)]
            choice_topk_str = '|'.join(f'{sid}:{cnt}' for sid, cnt in topk)

        # 归一化：congestion_edge_time / (|E| * T_total)
        denom = float(self._edge_count_valid) * float(self._sim_end) if self._edge_count_valid > 0 else 0.0
        congestion_edge_time_norm = (self.congestion_edge_time / denom) if denom > 0 else 0.0

        return {
            'completed':                completed,
            'total_agents':             total_agents,
            'served_trips_per_vehicle': round(served_trips_per_vehicle, 6),
            'avg_travel_time':          round(avg_travel_time, 4),
            'total_travel_time':        round(self.total_travel_time, 4),
            'congestion_edge_time':     self.congestion_edge_time,
            'congestion_total_time_any': self.congestion_total_time_any,
            'congestion_fraction_time_p1': round(self.congestion_fraction_time_p1, 4),
            'congestion_fraction_time_p5': round(self.congestion_fraction_time_p5, 4),
            'congestion_edge_time_norm': round(congestion_edge_time_norm, 8),
            'congestion_aot':           round(self.congestion_aot, 6),
            'avg_edge_occupancy_ratio': round(avg_edge_occupancy_ratio, 6),
            'max_edge_occupancy_ratio': round(self.max_edge_occupancy_ratio, 6),
            'power_flow_count':         pf_count,
            'total_overload_count':     overload,
            'avg_max_loading':          round(avg_max_loading, 4),
            'max_loading_ever':         round(max_loading, 4),
            'avg_voltage_violations':   round(avg_voltage_violations, 4),
            'max_voltage_violations':   round(v_viol_max, 4),

            # ---- 新增字段 ----
            'ev_hhi_avg':               round(ev_hhi_avg, 6),
            'ev_hhi_max':               round(ev_hhi_max, 6),
            'ev_total_kw_avg':          round(ev_total_kw_avg, 4),
            'ev_stress_avg':            round(ev_stress_avg, 6),
            'ev_stress_max':            round(ev_stress_max, 6),
            'station_policy':           getattr(self, 'station_policy', 'nearest'),  # ← 改动
            'station_choice_total':     choice_total,
            'station_choice_topk':      choice_topk_str,
        }


class FlowSimulator(BaseFlowSimulator):
    """
    边容量受限、节点不形成独立等待队列的仿真器。

    这里节点上的数字表示“从该节点所有出边出发的 agent 总数”。
    """

    def __init__(self, flow_net):
        assert issubclass(flow_net.__class__, NodeFreeFlowNet)
        super(FlowSimulator, self).__init__(flow_net)

    def agent_proc(self, agent, delay=0, new_comer=True):
        """FlowSimulator 中单个 agent 的完整生命周期。"""
        if delay: yield self.timeout(delay)
        yield self.graph.resource_of(agent.start).put(1)
        while 1:
            if agent.pre != agent.current:
                # agent 已经离开上一节点，需要释放上一节点占用。
                yield self.graph.resource_of(agent.pre).get(1)
                self._logs(agent.pre, agent.current, -1)

            # 到达终点后，统计完成次数并为其重新分配一个 OD 任务。
            if agent.is_finished():
                self.reset_agents_num += 1
                self.total_travel_time += agent._avg_travel_time    # ← 新增，reset 前累计
                agent.reset(od_pair=self.OD_pairs.sample())
                yield self.timeout(np.random.randint(10))  # random wait leads to uncertainty
                yield self.graph.resource_of(agent.start).put(1)
                continue

            # 根据当前规则选择下一跳。
            next_node = self.next_to_go(self.graph, agent)

            # if agent.idx ==50:
            #     print(f'[{agent.start} ==> {agent.dest}]:'
            #           f'{agent.pre}==>{agent.current}==>{next_node}')
            assert next_node != agent.current

            # 若边资源已满，SimPy 会让 agent 在这里等待。
            with self.graph.resource_btw(agent.current, next_node).request() as req:
                yield req
                self._logs(agent.current, next_node, 1)
                ett = self.graph.ett_seconds(agent.current, next_node)
                agent.pre = yield self.timeout(max(ett, 1), value=agent.current)
                agent.moveTo(next_node, travel_time=ett)

                if next_node != agent.dest:
                    yield self.graph.resource_of(next_node).put(1)


class CNSimulator(BaseFlowSimulator):
    """带节点滞留队列的拥挤网络仿真器，支持EV充电与电网潮流耦合。"""

    # 每隔多少仿真时间单位触发一次潮流计算
    POWER_FLOW_INTERVAL = 25
    # 快充功率
    _CHARGE_POWER_KW = 100.0
    # 每仿真步充入的电量（kWh）
    _CHARGE_KWH_PER_STEP = _CHARGE_POWER_KW / 100.0
    _FULL_CHARGE = 100.0       # kWh
    _CHARGE_THRESHOLD = _FULL_CHARGE / 2.0  # kWh，低于此值触发充电（50%电量）
    # 能耗：路网 _length 单位 = 真实米数/50，典型边约20~100
    # 设 0.05 kWh/unit → 典型边消耗 1~5 kWh，仿真期间能触发多次充电
    _CONSUMPTION_PER_LENGTH = 0.05  # kWh per _length unit

    def __init__(self, flow_net):
        super(CNSimulator, self).__init__(flow_net)
        self.lingering_agents = {i: Queue() for i in self.graph.nodes}

        # 充电站信息：station_id -> {igraph_node, bus_id, nums}
        self.station_info = {}
        # 反向索引：igraph_node -> station_id（一个节点只记第一个站）
        self.station_nodes = {}

        # 当前潮流窗口内各 bus 累计充电功率 (kW)
        self.charge_loads = {}

        # 潮流回调：由外部注入，签名 callback(charge_loads: dict) -> dict
        self.power_flow_callback = None

        # 电网特征缓存：bus_id -> 归一化线路负载率 (0~1)
        # 每次潮流计算后由回调结果更新，供规则实时读取
        self.bus_loading: dict = {}

        # 统计
        self.power_flow_count = 0
        self.total_overload_count = 0
        self.total_loading_sum = 0.0    # 各次PF最大负载率之和（%）
        self.max_loading_ever = 0.0     # 全局峰值线路负载率（%）
        self.pf_results = []  # [{time, overloaded_lines, converged, max_loading_percent}, ...]
        self.voltage_violations_sum = 0.0
        self.voltage_violations_count = 0
        self.max_voltage_violations = 0.0

        # ---- 新增：EV 充电负荷空间分布指标 ----
        self.ev_hhi_sum = 0.0          # 每次潮流触发时 HHI 的累计值
        self.ev_hhi_count = 0          # 有效 HHI 统计次数（total > 0 才计入）
        self.ev_hhi_max = 0.0          # 全程 HHI 最大值
        self.ev_total_kw_sum = 0.0     # 所有潮流时刻 EV 总充电功率 (kW) 的累计，用于辅助解释

        # ---- 新增：EV 负荷加权电网压力指标 ----
        self.ev_stress_sum = 0.0
        self.ev_stress_count = 0
        self.ev_stress_max = 0.0

        # ---- 新增：充电站选择策略 ----                         # ← 改动
        # 可选值: "nearest" | "grid_aware" | "soc_adaptive"      # ← 改动
        # "nearest" 与原逻辑完全一致（w_dist=1, w_load=0）        # ← 改动
        self.station_policy: str = "nearest"   # 默认行为：只按最近站选
        self.lambda_grid = 500.0               # 电网惩罚系数，默认给大一点，增强差异
        self.stress0 = 0.05                  # 压力阈值
        self.station_choice_debug = False   # 保留，不再影响真实统计
        self.station_choice_total = 0
        self.station_choice_counter = {}
        self.station_choice_topk = 5

        # 兼容旧字段名（如果别处还在用）
        self.station_choice_counts = self.station_choice_counter

    # ------------------------------------------------------------------
    # 充电站接口
    # ------------------------------------------------------------------

    def setup_stations(self, station_info: dict):
        """注入充电站信息，建立正反向索引。

        station_info 格式：
            {station_id: {'igraph_node': int, 'bus_id': int, 'nums': int, ...}}
        """
        self.station_info = station_info
        self.station_nodes = {}
        for sid, info in station_info.items():
            node = info['igraph_node']
            if node not in self.station_nodes:
                self.station_nodes[node] = sid

    def find_nearest_station(self, node):
        """返回距离 node 最近的充电站 (station_id, bus_id)。"""
        if not self.station_info:
            return None, None
        best_sid, best_bus, best_dist = None, None, float('inf')
        for sid, info in self.station_info.items():
            d = self.graph.floyd_distance[node][info['igraph_node']]
            if d < best_dist:
                best_dist = d
                best_sid = sid
                best_bus = info['bus_id']
        return best_sid, best_bus

    def select_best_station(self, agent, bus_loading_dict, w_dist=0.01, w_load=0.5):
        """
        根据 self.station_policy 选择最佳充电站，返回 station_id。

        策略：
        nearest:
            cost = w_dist*D(i,s)
        grid_aware:
            cost = w_dist*D(i,s) + lambda_grid * penalty(stress_bus(s))
            lambda_grid = lambda0
        soc_adaptive:
            lambda_grid = lambda0 * soc
            soc 越高，越在意低压力站；soc 越低，越偏向最近站

        说明：
        - stress_bus(s) 从 bus_loading_dict 读取，取不到则 0
        - penalty(stress) = max(0, stress - stress0)^2
        - 保留原函数签名，外部接口不变
        """
        if not self.station_info:
            return None

        policy = getattr(self, 'station_policy', 'nearest')
        #print("policy:", policy)
        lambda0 = float(getattr(self, 'lambda_grid', 500.0))
        stress0 = float(getattr(self, 'stress0', 0.05))
        #print(f"bus_loading_dict: {bus_loading_dict}")
        def _stress(bus_id):
            try:
                if isinstance(bus_loading_dict, dict):
                    return float(bus_loading_dict.get(bus_id, 0.0))
                return float(bus_loading_dict[bus_id])
            except Exception:
                return 0.0

        def _penalty(stress):
            return max(0.0, stress - stress0) ** 2

        # soc = battery_level / battery_capacity
        try:
            soc = float(agent.battery_level) / self._FULL_CHARGE
        except Exception:
            soc = 0.0
        soc = min(1.0, max(0.0, soc))

        best_sid = None
        best_cost = float('inf')
        best_dist = float('inf')

        for sid, info in self.station_info.items():
            station_node = info['igraph_node']
            bus_id = info['bus_id']

            dist = float(self.graph.floyd_distance[agent.current][station_node])
            stress = _stress(bus_id)
            penalty = _penalty(stress)
            
            if policy == 'nearest':
                cost = w_dist*dist

            elif policy == 'grid_aware':
                cost = w_dist*dist + lambda0 * penalty

            elif policy == 'soc_adaptive':
                lambda_grid = lambda0 * soc
                cost = w_dist*dist + lambda_grid * penalty

            else:
                cost = w_dist*dist  # 未知策略回退 nearest

            #print(f"Station {sid}: bus_id={bus_id}, cost={cost:.2f}, dist={w_dist*dist:.2f}, stress={stress:.2f}, penalty={penalty:.4f}")

            # tie-break：cost 相同则选更近的
            if (cost < best_cost) or (cost == best_cost and dist < best_dist):
                best_cost = cost
                best_dist = dist
                best_sid = sid

        if best_sid is not None:
            self.station_choice_total += 1
            self.station_choice_counter[best_sid] = (
                self.station_choice_counter.get(best_sid, 0) + 1
            )

        return best_sid

    def station_node(self, station_id):
        """返回充电站对应的 igraph 节点整数索引。"""
        return self.station_info[station_id]['igraph_node']

    def route_to_station(self, current, station_id):
        """返回从 current 前往充电站的下一跳节点。"""
        target = self.station_node(station_id)
        if current == target:
            return current
        paths = self.graph.get_shortest_paths(
            current, to=target,
            weights=self.graph.WEIGTH_FIELD,
            output='vpath'
        )
        if paths and len(paths[0]) > 1:
            return paths[0][1]
        return current

    # ------------------------------------------------------------------
    # 潮流触发进程
    # ------------------------------------------------------------------

    def _power_flow_proc(self):
        """SimPy 进程：每隔 POWER_FLOW_INTERVAL 时间单位触发一次潮流计算。

        无论当前是否有 EV 充电负荷，均触发计算以追踪动态背景负荷状态。
        """
        while True:
            yield self.timeout(self.POWER_FLOW_INTERVAL)
            
            # ---- HHI 使用窗口平均功率（kW_sum / interval），与电网注入口径一致 ----
            # charge_loads 存的是窗口内累计 kW-step，                           # ← 改动
            # callback 注入时换算：mw = kw_sum / 1000 / POWER_FLOW_INTERVAL     # ← 改动
            # 这里同步换算成平均 kW，确保 HHI 反映真实功率分布，而非累计量。  # ← 改动
            _interval = max(1, self.POWER_FLOW_INTERVAL)                         # ← 改动
            _avg_kw_dict = {                                                     # ← 改动
                bus_id: max(0.0, kw_sum / _interval)                            # ← 改动
                for bus_id, kw_sum in self.charge_loads.items()                  # ← 改动
            }                                                                    # ← 改动
            _loads = list(_avg_kw_dict.values())                                 # ← 改动
            _total_kw = sum(_loads)                                              # ← 改动
            self.ev_total_kw_sum += _total_kw                                    # 辅助统计（单位：平均kW）
            if _total_kw > 0:                                                    # ← 改动（原：_total_kw > 0）
                _hhi = sum((l / _total_kw) ** 2 for l in _loads if l > 0)      # ← 改动（原：用 _snapshot 累计量）
                self.ev_hhi_sum += _hhi
                self.ev_hhi_count += 1
                if _hhi > self.ev_hhi_max:
                    self.ev_hhi_max = _hhi
            # ---- HHI 计算结束，以下原代码完全不变 ----

            result = self.power_flow_callback(dict(self.charge_loads))
            self.power_flow_count += 1
            overloaded = result.get('overloaded_lines', 0)
            max_loading = result.get('max_loading_percent', 0.0)

            v_viol = result.get('voltage_violations', 0)
            self.voltage_violations_sum += v_viol
            self.voltage_violations_count += 1
            if v_viol > self.max_voltage_violations:
                self.max_voltage_violations = v_viol

            self.total_overload_count += overloaded
            self.total_loading_sum += max_loading
            self.max_loading_ever = max(self.max_loading_ever, max_loading)
            self.pf_results.append({
                'time': self.now,
                'overloaded_lines': overloaded,
                'converged': result.get('converged', False),
                'max_loading_percent': max_loading,
            })
            if 'bus_loading' in result:
                self.bus_loading = result['bus_loading']

            # ---- 新增：计算 EV 负荷加权电网压力 ev_stress ----
            def _bus_stress(bus_id):
                src = self.bus_loading
                try:
                    if isinstance(src, dict):
                        return float(src.get(bus_id, 0.0))
                    return float(src[bus_id])
                except Exception:
                    return 0.0

            _positive_loads = {
                bus_id: kw for bus_id, kw in _avg_kw_dict.items() if kw > 0
            }
            _positive_total = sum(_positive_loads.values())

            if _positive_total > 0:
                _stress = sum(
                    (kw / _positive_total) * _bus_stress(bus_id)
                    for bus_id, kw in _positive_loads.items()
                )
                self.ev_stress_sum += _stress
                self.ev_stress_count += 1
                if _stress > self.ev_stress_max:
                    self.ev_stress_max = _stress
            # ---- 新增结束 ----

            self.charge_loads.clear()

    def evaluate_run(self, rule: Callable, end):
        """重写以在仿真开始时启动潮流触发进程，并随机化 agent 初始电量。"""
        # 用独立 RNG 随机化电量，避免干扰主仿真随机流
        self._sim_end = float(end)
        _bat_rng = np.random.RandomState(self._seed + 42)
        for agent in self.agents:
            agent.battery_level = float(_bat_rng.uniform(5.0, self._FULL_CHARGE))
        if self.power_flow_callback is not None:
            self.process(self._power_flow_proc())
        return super().evaluate_run(rule, end)

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------

    def _notify_lingering(self, pre):
        """当前节点腾出位置后，尝试唤醒一个仍在等待的 agent。"""
        if self.lingering_agents[pre].empty():
            return
        agent = self.lingering_agents[pre].get_nowait()
        self.process(self.agent_proc(agent, new_comer=False))

    # ------------------------------------------------------------------
    # Agent 生命周期协程
    # ------------------------------------------------------------------

    def agent_proc(self, agent, delay=0, new_comer=True):
        """CNSimulator 中单个 agent 的完整生命周期。"""
        if delay:
            yield self.timeout(delay)
        if new_comer:
            yield self.graph.resource_of(agent.current).put(1)
            self._logs(agent.current, agent.current, 1)

        while True:
            # 节点切换后更新日志并唤醒等待者
            if agent.pre != agent.current:
                self._logs(agent.pre, agent.current, -1)
                self._logs(agent.current, agent.current, 1)
                self._notify_lingering(agent.pre)

            # ---- 到达终点：统计并重置 ----
            if agent.is_finished():
                self.reset_agents_num += 1
                self.total_travel_time += agent._avg_travel_time    # ← 新增，reset 前累计
                yield self.graph.resource_of(agent.dest).get(1)
                self._logs(agent.dest, agent.dest, -1)
                agent.reset(od_pair=self.OD_pairs.sample())
                yield self.timeout(np.random.randint(10))
                yield self.graph.resource_of(agent.start).put(1)
                self._logs(agent.start, agent.start, 1)
                continue

            # ---- 充电中：在充电站节点执行充电 ----
            if agent.is_charging and agent.charge_station_id is not None:
                if agent.current == self.station_node(agent.charge_station_id):
                    # 充一步
                    agent.battery_level = min(
                        self._FULL_CHARGE,
                        agent.battery_level + self._CHARGE_KWH_PER_STEP
                    )
                    bus_id = self.station_info[agent.charge_station_id]['bus_id']
                    self.charge_loads[bus_id] = (
                        self.charge_loads.get(bus_id, 0.0) + self._CHARGE_POWER_KW
                    )
                    if agent.battery_level >= self._FULL_CHARGE * 0.95:
                        agent.is_charging = False
                        agent.charge_station_id = None
                        agent.charge_target_node = None   # ← 清除锁定，恢复正常路由
                    yield self.timeout(1)
                    continue
                else:
                    next_node = self.route_to_station(
                        agent.current, agent.charge_station_id
                    )
            
            # ---- 电量不足：触发充电流程（首次选站并锁定）----
            elif agent.battery_level < self._CHARGE_THRESHOLD and self.station_info:
                if agent.charge_station_id is None:
                    sid = self.select_best_station(agent, self.bus_loading)
                    if sid is not None:
                        agent.charge_station_id = sid
                        agent.charge_target_node = self.station_node(sid)
                        agent.is_charging = True

                if agent.charge_station_id is not None:
                    next_node = self.route_to_station(
                        agent.current, agent.charge_station_id
                    )
                else:
                    next_node = self.next_to_go(self.graph, agent)

            # ---- 正常行驶 ----
            else:
                next_node = self.next_to_go(self.graph, agent)

            # 规则返回原地：进入等待队列
            if next_node == agent.current:
                agent.pre = agent.current
                self.lingering_agents[agent.current].put_nowait(agent)
                break

            # 消耗电量（使用边的 _length 属性换算）
            try:
                edge_len = self.graph.edge_length(agent.current, next_node)
            except Exception:
                edge_len = 1.0
            agent.battery_level = max(
                0.0, agent.battery_level - edge_len * self._CONSUMPTION_PER_LENGTH
            )

            # 占用边资源并行驶
            with self.graph.resource_btw(agent.current, next_node).request() as req:
                yield req
                yield self.graph.resource_of(agent.current).get(1)
                self._logs(agent.current, agent.current, -1)
                self._logs(agent.current, next_node, 1)
                ett = self.graph.ett_seconds(agent.current, next_node)
                agent.pre = yield self.timeout(max(ett, 1), value=agent.current)
                agent.moveTo(next_node, travel_time=ett)
                yield self.graph.resource_of(next_node).put(1)
