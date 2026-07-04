# forecasting/models/parallel_st_mamba.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from einops import rearrange
from typing import Union
from einops import rearrange, repeat # 将 repeat 导入
# --- 辅助模块 (可复用或在此重新定义) ---
class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps; self.weight = nn.Parameter(torch.ones(d_model))
    def forward(self, x): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

@dataclass
class ModelArgs_PST:
    d_model: int; n_layer: int; adj_matrix: torch.Tensor
    d_state: int = 16; expand: int = 2; dt_rank: Union[int, str] = 'auto'; d_conv: int = 4
    def __post_init__(self):
        self.d_inner = int(self.expand * self.d_model)
        if self.dt_rank == 'auto': self.dt_rank = math.ceil(self.d_model / 16)

class MambaBlock(nn.Module): # 标准Mamba块 (同上)
    def __init__(self, args: ModelArgs_PST):
        super().__init__()
        self.args = args; self.in_proj = nn.Linear(args.d_model, args.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(in_channels=args.d_inner, out_channels=args.d_inner, bias=True, kernel_size=args.d_conv, groups=args.d_inner, padding=args.d_conv - 1)
        self.x_proj = nn.Linear(args.d_inner, args.dt_rank + args.d_state * 2, bias=False)
        self.dt_proj = nn.Linear(args.dt_rank, args.d_inner, bias=True)
        A = repeat(torch.arange(1, args.d_state + 1), 'n -> d n', d=args.d_inner)
        self.A_log = nn.Parameter(torch.log(A)); self.D = nn.Parameter(torch.ones(args.d_inner))
        self.out_proj = nn.Linear(args.d_inner, args.d_model, bias=False)
    def forward(self, x):
        (b, l, d) = x.shape; x_and_res = self.in_proj(x)
        (x, res) = x_and_res.split(split_size=[self.args.d_inner, self.args.d_inner], dim=-1)
        x = rearrange(x, 'b l d_in -> b d_in l'); x = self.conv1d(x)[:, :, :l]
        x = rearrange(x, 'b d_in l -> b l d_in'); x = F.silu(x)
        y = self.ssm(x); y = y * F.silu(res)
        return self.out_proj(y)
    def ssm(self, x):
        (d_in, n_state) = self.A_log.shape; A = -torch.exp(self.A_log.float()); D = self.D.float()
        x_dbl = self.x_proj(x)
        (delta, B, C) = x_dbl.split(split_size=[self.args.dt_rank, n_state, n_state], dim=-1)
        delta = F.softplus(self.dt_proj(delta))
        y = self.selective_scan(x, delta, A, B, C, D)
        return y
    def selective_scan(self, u, delta, A, B, C, D):
        (b, l, d_in) = u.shape; n = A.shape[1]
        deltaA = torch.exp(torch.einsum('b l d, d n -> b l d n', delta, A))
        deltaB_u = torch.einsum('b l d, b l n, b l d -> b l d n', delta, B, u)
        x_state = torch.zeros((b, d_in, n), device=deltaA.device); ys = []
        for i in range(l):
            x_state = deltaA[:, i] * x_state + deltaB_u[:, i]
            y = torch.einsum('b d n, b n -> b d', x_state, C[:, i, :]); ys.append(y)
        y = torch.stack(ys, dim=1); y = y + u * D
        return y
        
# --- 核心并行块 ---
class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, adj_matrix):
        super().__init__()
        self.adj = nn.Parameter(adj_matrix, requires_grad=False)
        self.linear = nn.Linear(in_dim, out_dim)
    def forward(self, x):
        # 优化：使用 einsum 实现更清晰的图卷积
        support = self.linear(x) # -> (B, L, N, F_out)
        out = torch.einsum("nm,blmf->blnf", self.adj, support)
        return F.relu(out)

class ParallelFusionBlock(nn.Module):
    def __init__(self, args: ModelArgs_PST):
        super().__init__()
        # 时间分支
        self.temporal_branch = MambaBlock(args)
        self.norm_t = RMSNorm(args.d_model)
        # 空间分支
        self.spatial_branch = GCNLayer(args.d_model, args.d_model, args.adj_matrix)
        self.norm_s = RMSNorm(args.d_model)
        # 融合门
        self.gate = nn.Sequential(nn.Linear(args.d_model * 2, args.d_model), nn.Sigmoid())
        
    def forward(self, x):
        # x shape: (B, L, N, D_model)
        b, l, n, d = x.shape
        residual = x
        
        # 时间分支处理
        x_t_in = rearrange(self.norm_t(x), 'b l n d -> (b n) l d')
        x_t_out = self.temporal_branch(x_t_in)
        x_t = rearrange(x_t_out, '(b n) l d -> b l n d', b=b)
        
        # 空间分支处理
        x_s = self.spatial_branch(self.norm_s(x))
        
        # 门控融合
        fusion_gate = self.gate(torch.cat([x_t, x_s], dim=-1))
        fused_output = fusion_gate * x_t + (1 - fusion_gate) * x_s
        
        return fused_output + residual

# --- 主模型与适配器 ---
class ParallelSTMamba_Adapter(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.num_nodes = kwargs['num_nodes']
        self.input_dim = kwargs['input_dim']
        self.out_steps = kwargs['horizon']
        self.d_model = kwargs.get('d_model', 64)

        adj = kwargs['adj_matrix']
        norm_adj_matrix = F.softmax(adj + torch.eye(adj.size(0), device=adj.device), dim=1)

        self.model_args = ModelArgs_PST(
            d_model=self.d_model,
            n_layer=kwargs.get('n_layer', 3),
            adj_matrix=norm_adj_matrix
        )
        self.input_proj = nn.Linear(self.input_dim, self.d_model)
        self.layers = nn.ModuleList([ParallelFusionBlock(self.model_args) for _ in range(self.model_args.n_layer)])
        self.forecasting_head = nn.Linear(self.d_model, self.out_steps)

    def forward(self, x_sequence):
        # x_sequence shape: (B, L, N, F)
        x = self.input_proj(x_sequence) # -> (B, L, N, D)
        for layer in self.layers:
            x = layer(x)
        
        last_step_output = x[:, -1, :, :] # -> (B, N, D)
        prediction = self.forecasting_head(last_step_output) # -> (B, N, H)
        return prediction.permute(0, 2, 1) # -> (B, H, N)