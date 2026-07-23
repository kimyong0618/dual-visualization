"""仿真中的 agent 定义。"""
import numpy as np


class Agent(object):
    """表示一个在路网上不断重复执行 OD 任务的 agent。

    属性说明
    --------
    idx:
        agent 的唯一编号。
    start / dest:
        当前任务的起点与终点。
    current / pre:
        当前节点与上一时刻所在节点。
    path:
        本轮任务中已经访问过的节点集合，可用于避免回路。
    avg_travel_time:
        历史平均旅行时间。
    _avg_travel_time:
        当前这一轮任务累计的旅行时间。
    """

    def __init__(self, idx, start, dest):
        super(Agent, self).__init__()
        self.idx = idx
        self.start = start
        self.dest = dest
        self.current = self.start
        self.pre = self.start

        self.repeated_run = 0
        self.avg_travel_time = 0
        self._avg_travel_time = 0

        self.path = {self.start}

        # ==== 新增电动汽车参数 ====
        self.battery_capacity = 100.0  # kWh，统一设定
        self.battery_level = 100.0     # kWh，初始满电
        self.charge_power = 100.0      # kW，统一快充
        self.is_charging = False      # 是否正在充电
        self.charge_station_id = None # 当前充电站编号
        self.charge_start_time = None # 充电开始时间
        self.charge_target_node = None   # ← 新增：锁定的充电站路网节点

    def moveTo(self, node, travel_time=None):
        """将 agent 移动到新节点，并累计本轮旅行时间。"""
        self.current = node
        self.path.add(node)
        if travel_time is not None:
            self._avg_travel_time += travel_time

    def reset(self, od_pair:tuple = None):
        """在完成一轮任务后重置 agent 状态。

        如果给定新的 OD 对，则下一轮会按新的起终点重新出发。
        """
        if od_pair is not None:
            self.start,self.dest = od_pair
        self.avg_travel_time = (self.avg_travel_time * self.repeated_run
                                + self._avg_travel_time)/(self.repeated_run+1)

        self.current = self.start
        self.pre = self.start
        self.repeated_run += 1
        self.path = {self.start}

        # ==== 重置电量和充电状态 ==== （继承电量）
        # self.battery_level = self.battery_capacity
        # self.battery_level = float(np.random.uniform(5.0, 40.0)) 
        self.is_charging = False
        self.charge_station_id = None
        self.charge_start_time = None
        self.charge_target_node = None

    def is_finished(self):
        """判断 agent 是否已经到达终点。"""
        return self.current == self.dest


    def __str__(self):
        return f'Agent[{self.idx}]({self.start} => {self.dest})'
