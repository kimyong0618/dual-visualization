# forecasting/models/tri_mamba.py
"""
Tri_Mamba: Triple-Branch Selective State Spaces
       —— 基于可解释三分支架构的电网负荷与能耗高效时空预测方法

针对高比例新能源接入下电网负荷与能耗预测中需要同时刻画短时波动、周期惯性、
跨节点空间耦合、跨时段长程依赖与全局一致性扰动等复杂机制的问题，本方法从
电网运行机理出发，将复杂的时空动力学解耦为三个相互补充的正交视角，并行提取
后通过自适应门控融合，形成对多节点、多步长电网负荷与能耗曲线的统一预测。
兼顾模型精度、计算效率与结构可解释性。

三分支设计:
1. 时序演化分支 (Temporal, Mamba): 反映负荷惯性与周期规律，捕获长程时序依赖
2. 空间拓扑分支 (Spatial, GCN):    反映电网物理连接与局部潮流关联
3. 全局协同分支 (Global, Cross-Dim Attention): 反映跨区域同步波动与跨维关联，
   在 (时间×空间) 全局平面上建立长程交互

融合方式: 自适应门控网络按节点动态学习三个分支的权重 (softmax)，实现动态融合。

参考:
- Mamba (S6) 选择式状态空间模型 (Gu & Dao)
- 时空图卷积与全局注意力机制
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from einops import rearrange, repeat
from typing import Union


# ==================== 基础模块 ====================
class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization"""
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


@dataclass
class ModelArgs_Tri:
    d_model: int
    n_layer: int
    adj_matrix: torch.Tensor
    d_state: int = 16
    expand: int = 2
    dt_rank: Union[int, str] = 'auto'
    d_conv: int = 4
    num_heads: int = 4  # 跨维注意力的头数

    def __post_init__(self):
        self.d_inner = int(self.expand * self.d_model)
        if self.dt_rank == 'auto':
            self.dt_rank = math.ceil(self.d_model / 16)


class MambaBlock(nn.Module):
    """标准 Mamba 块用于时间分支"""
    def __init__(self, args: ModelArgs_Tri):
        super().__init__()
        self.args = args
        self.in_proj = nn.Linear(args.d_model, args.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=args.d_inner, out_channels=args.d_inner,
            bias=True, kernel_size=args.d_conv,
            groups=args.d_inner, padding=args.d_conv - 1
        )
        self.x_proj = nn.Linear(args.d_inner, args.dt_rank + args.d_state * 2, bias=False)
        self.dt_proj = nn.Linear(args.dt_rank, args.d_inner, bias=True)
        A = repeat(torch.arange(1, args.d_state + 1), 'n -> d n', d=args.d_inner)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(args.d_inner))
        self.out_proj = nn.Linear(args.d_inner, args.d_model, bias=False)

    def forward(self, x):
        (b, l, d) = x.shape
        x_and_res = self.in_proj(x)
        (x, res) = x_and_res.split(split_size=[self.args.d_inner, self.args.d_inner], dim=-1)
        x = rearrange(x, 'b l d_in -> b d_in l')
        x = self.conv1d(x)[:, :, :l]
        x = rearrange(x, 'b d_in l -> b l d_in')
        x = F.silu(x)
        y = self.ssm(x)
        y = y * F.silu(res)
        return self.out_proj(y)

    def ssm(self, x):
        (d_in, n_state) = self.A_log.shape
        A = -torch.exp(self.A_log.float())
        D = self.D.float()
        x_dbl = self.x_proj(x)
        (delta, B, C) = x_dbl.split(split_size=[self.args.dt_rank, n_state, n_state], dim=-1)
        delta = F.softplus(self.dt_proj(delta))
        y = self.selective_scan(x, delta, A, B, C, D)
        return y

    def selective_scan(self, u, delta, A, B, C, D):
        (b, l, d_in) = u.shape
        n = A.shape[1]
        deltaA = torch.exp(torch.einsum('b l d, d n -> b l d n', delta, A))
        deltaB_u = torch.einsum('b l d, b l n, b l d -> b l d n', delta, B, u)
        x_state = torch.zeros((b, d_in, n), device=deltaA.device)
        ys = []
        for i in range(l):
            x_state = deltaA[:, i] * x_state + deltaB_u[:, i]
            y = torch.einsum('b d n, b n -> b d', x_state, C[:, i, :])
            ys.append(y)
        y = torch.stack(ys, dim=1)
        y = y + u * D
        return y


class GCNLayer(nn.Module):
    """标准图卷积层用于空间分支"""
    def __init__(self, in_dim, out_dim, adj_matrix):
        super().__init__()
        self.adj = nn.Parameter(adj_matrix, requires_grad=False)
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        # x: (B, L, N, F_in) -> (B, L, N, F_out)
        support = self.linear(x)
        out = torch.einsum("nm,blmf->blnf", self.adj, support)
        return F.relu(out)


class CrossDimensionalAttention(nn.Module):
    """
    跨维度注意力模块

    在 (L, N) 平面上计算全局注意力，捕获时空之间的全局依赖关系。
    相比传统的单独时间或空间注意力，跨维注意力可以发现 "某个时间点的某个节点"
    与 "另一个时间点的另一个节点" 之间的直接关联。
    """
    def __init__(self, d_model, num_heads=4):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv_proj = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)

        # 用于稳定训练的参数
        self.dropout = nn.Dropout(0.1)
        self.norm = RMSNorm(d_model)

    def forward(self, x):
        """
        Args:
            x: (B, L, N, D)
        Returns:
            out: (B, L, N, D)
        """
        B, L, N, D = x.shape
        residual = x

        # 归一化
        x = self.norm(x)

        # 计算Q, K, V
        qkv = self.qkv_proj(x).reshape(B, L, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=3)  # 每个: (B, L, N, heads, head_dim)

        # 在 L*N 维度上展平，计算全局时空注意力
        q = q.flatten(1, 2).transpose(1, 2)  # (B, heads, L*N, head_dim)
        k = k.flatten(1, 2).transpose(1, 2)
        v = v.flatten(1, 2).transpose(1, 2)

        # 计算注意力分数
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, heads, L*N, L*N)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # 应用注意力
        out = attn @ v  # (B, heads, L*N, head_dim)
        out = out.transpose(1, 2).reshape(B, L, N, D)
        out = self.out_proj(out)

        return out + residual


class TripleBranchFusionBlock(nn.Module):
    """
    三分支融合块

    包含:
    1. 时间分支: Mamba 处理时序依赖
    2. 空间分支: GCN 处理空间依赖
    3. 跨维分支: Cross-Dimensional Attention 捕获全局时空交互
    4. 自适应门控: 动态融合三个分支的输出
    """
    def __init__(self, args: ModelArgs_Tri):
        super().__init__()
        self.d_model = args.d_model

        # 三个分支
        self.temporal_branch = MambaBlock(args)
        self.spatial_branch = GCNLayer(args.d_model, args.d_model, args.adj_matrix)
        self.cross_dim_branch = CrossDimensionalAttention(args.d_model, args.num_heads)

        # 分支归一化
        self.norm_t = RMSNorm(args.d_model)
        self.norm_s = RMSNorm(args.d_model)

        # 三分支门控融合
        self.gate_network = nn.Sequential(
            nn.Linear(args.d_model * 3, args.d_model * 2),
            nn.ReLU(),
            nn.Linear(args.d_model * 2, 3),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        """
        Args:
            x: (B, L, N, D)
        Returns:
            out: (B, L, N, D)
        """
        residual = x
        B, L, N, D = x.shape

        # 时间分支: Mamba (需要对节点维度进行reshape)
        x_t = self.norm_t(x)
        x_t_reshaped = rearrange(x_t, 'b l n d -> (b n) l d')
        x_t_out = self.temporal_branch(x_t_reshaped)
        x_t_out = rearrange(x_t_out, '(b n) l d -> b l n d', b=B)

        # 空间分支: GCN
        x_s = self.norm_s(x)
        x_s_out = self.spatial_branch(x_s)

        # 跨维度分支: Cross-Dimensional Attention
        x_c_out = self.cross_dim_branch(x)

        # 拼接三个分支的输出用于门控计算
        concat_features = torch.cat([x_t_out, x_s_out, x_c_out], dim=-1)  # (B, L, N, 3D)

        # 计算门控权重 (在最后维度上计算，得到每个位置的3个权重)
        gate_logits = self.gate_network(concat_features.mean(dim=1, keepdim=True))  # (B, 1, N, 3)
        gate_weights = F.softmax(gate_logits, dim=-1)  # (B, 1, N, 3)

        # 分离权重
        w_t = gate_weights[..., 0:1]  # (B, 1, N, 1)
        w_s = gate_weights[..., 1:2]
        w_c = gate_weights[..., 2:3]

        # 加权融合
        fused = w_t * x_t_out + w_s * x_s_out + w_c * x_c_out

        return fused + residual


# ==================== 主模型 ====================
class Tri_Mamba(nn.Module):
    """
    Tri-Mamba: Triple-Branch Selective State Spaces (可解释三分支时空预测模型)

    架构:
        Input (B, L, N, F_in)
            ↓
        Input Projection
            ↓
        [TripleBranchFusionBlock] × n_layer
            ├─ Temporal Branch  (Mamba)       —— 时序演化: 负荷惯性与周期规律
            ├─ Spatial Branch   (GCN)         —— 空间拓扑: 物理连接与局部潮流
            ├─ Global Branch    (Cross-Dim Attention) —— 全局协同: 跨区域/跨维关联
            └─ Adaptive Gated Fusion           —— 自适应门控动态融合三分支
            ↓
        Output Projection (取最后时间步)
            ↓
        Output (B, H, N)
    """
    def __init__(self, **kwargs):
        super().__init__()
        self.num_nodes = kwargs['num_nodes']
        self.input_dim = kwargs['input_dim']
        self.out_steps = kwargs['horizon']
        self.d_model = kwargs.get('d_model', 64)

        # 邻接矩阵归一化
        adj = kwargs['adj_matrix']
        norm_adj_matrix = F.softmax(adj + torch.eye(adj.size(0), device=adj.device), dim=1)

        # 模型配置
        self.model_args = ModelArgs_Tri(
            d_model=self.d_model,
            n_layer=kwargs.get('n_layer', 3),
            adj_matrix=norm_adj_matrix,
            num_heads=kwargs.get('num_heads', 4),
            d_state=kwargs.get('d_state', 16)
        )

        # 输入投影
        self.input_proj = nn.Linear(self.input_dim, self.d_model)

        # 堆叠三分支融合块
        self.layers = nn.ModuleList([
            TripleBranchFusionBlock(self.model_args)
            for _ in range(self.model_args.n_layer)
        ])

        # 输出投影
        self.forecasting_head = nn.Linear(self.d_model, self.out_steps)

    def forward(self, x_sequence):
        """
        Args:
            x_sequence: (B, L, N, F_in) - batch, lookback, nodes, features
        Returns:
            prediction: (B, H, N) - batch, horizon, nodes
        """
        # 输入投影
        x = self.input_proj(x_sequence)  # (B, L, N, D)

        # 通过堆叠的融合块
        for layer in self.layers:
            x = layer(x)

        # 取最后时间步
        last_step_output = x[:, -1, :, :]  # (B, N, D)

        # 预测
        prediction = self.forecasting_head(last_step_output)  # (B, N, H)

        # 调整输出形状
        return prediction.permute(0, 2, 1)  # (B, H, N)


# 适配器类名 (保持与原有代码风格一致)
class Tri_Mamba_Adapter(nn.Module):
    """适配器包装类，与 main.py 中的调用方式兼容"""
    def __init__(self, **kwargs):
        super().__init__()
        self.model = Tri_Mamba(**kwargs)

    def forward(self, x_sequence):
        return self.model(x_sequence)
