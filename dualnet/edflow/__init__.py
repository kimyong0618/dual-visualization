"""edflow 包对外导出的核心对象。

这个包提供项目自己的离散事件交通流仿真框架：
1. `FlowSimulator` / `CNSimulator` 负责事件调度；
2. `FlowNet` / `NodeFreeFlowNet` 负责网络与资源建模；
3. `Agent` 表示单个移动体。
"""

from .Engine import CNSimulator,FlowSimulator
from .Network import FlowNet,NodeFreeFlowNet
from .Agent import Agent
