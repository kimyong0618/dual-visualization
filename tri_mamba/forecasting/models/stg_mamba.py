# forecasting/models/stg_mamba.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from einops import rearrange
from typing import Union
from einops import rearrange, repeat # 将 repeat 导入
# --- 辅助模块 ---
class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

@dataclass
class ModelArgs:
    d_model: int
    n_layer: int
    adj_matrix: torch.Tensor
    d_state: int = 16
    expand: int = 2
    dt_rank: Union[int, str] = 'auto'
    d_conv: int = 4
    K: int = 3 # GCN的阶数
    
    def __post_init__(self):
        self.d_inner = int(self.expand * self.d_model)
        if self.dt_rank == 'auto':
            self.dt_rank = math.ceil(self.d_model / 16)

# --- 核心模块 ---
class DynamicFilterGCN(nn.Module):
    """
    一个简化的动态滤波器GCN。
    修正了 __init__ 方法的参数签名以匹配调用。
    """
    # 修正：__init__ 签名现在接受 in_dim 和 out_dim
    def __init__(self, in_dim, out_dim, adj_matrix, k_hop):
        super().__init__()
        self.k_hop = k_hop
        self.static_adj = nn.Parameter(adj_matrix, requires_grad=False)
        self.dynamic_filter = nn.Parameter(torch.randn(adj_matrix.shape))
        
        # 修正：使用 in_dim 和 out_dim 来定义线性层
        self.transform = nn.Linear(in_dim, out_dim)
        self.hops = nn.ModuleList([nn.Linear(in_dim, out_dim) for _ in range(k_hop)])
        
    def forward(self, x):
        # x shape: (B, L, N, D)
        combined_adj = F.softmax(self.static_adj + self.dynamic_filter, dim=1)

        supports = []
        for k in range(self.k_hop):
            x_hop = x
            for _ in range(k + 1):
                x_hop = torch.einsum("nm,blmf->blnf", combined_adj, x_hop)
            supports.append(self.hops[k](x_hop))
        
        return torch.stack(supports, dim=0).sum(0) + self.transform(x)

class MambaBlock(nn.Module):
    # (这是一个标准的MambaBlock，与上一回答中的版本相同)
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.in_proj = nn.Linear(args.d_model, args.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(in_channels=args.d_inner, out_channels=args.d_inner,
                                bias=True, kernel_size=args.d_conv,
                                groups=args.d_inner, padding=args.d_conv - 1)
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
        # selective_scan implementation (from previous answer)
        y = self.selective_scan(x, delta, A, B, C, D)
        return y
    
    def selective_scan(self, u, delta, A, B, C, D):
        (b, l, d_in) = u.shape; n = A.shape[1]
        deltaA = torch.exp(torch.einsum('b l d, d n -> b l d n', delta, A))
        deltaB_u = torch.einsum('b l d, b l n, b l d -> b l d n', delta, B, u)
        x_state = torch.zeros((b, d_in, n), device=deltaA.device)
        ys = []
        for i in range(l):
            x_state = deltaA[:, i] * x_state + deltaB_u[:, i]
            y = torch.einsum('b d n, b n -> b d', x_state, C[:, i, :])
            ys.append(y)
        y = torch.stack(ys, dim=1); y = y + u * D
        return y

class ResidualBlock(nn.Module):
    """
    残差块，清晰地定义了 GCN -> Mamba 的处理流程
    """
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.gcn = DynamicFilterGCN(args.d_model, args.d_model, args.adj_matrix, args.K)
        self.gcn_norm = RMSNorm(args.d_model)
        self.mamba = MambaBlock(args)
        self.mamba_norm = RMSNorm(args.d_model)

    def forward(self, x):
        b, l, n, d = x.shape
        # GCN branch
        x_gcn = self.gcn(self.gcn_norm(x))
        # Mamba branch
        x_reshaped = rearrange(x, 'b l n d -> (b n) l d')
        x_mamba = self.mamba(self.mamba_norm(x_reshaped))
        x_mamba_reshaped = rearrange(x_mamba, '(b n) l d -> b l n d', b=b)
        # Residual connection
        return x + x_gcn + x_mamba_reshaped

# --- 主模型与适配器 ---
class STG_Mamba_Adapter(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.num_nodes = kwargs['num_nodes']
        self.input_dim = kwargs['input_dim']
        self.out_steps = kwargs['horizon']
        
        adj = kwargs['adj_matrix']
        norm_adj_matrix = F.softmax(adj + torch.eye(adj.size(0), device=adj.device), dim=1)

        self.model_args = ModelArgs(
            d_model=kwargs.get('d_model', 64),
            n_layer=kwargs.get('n_layer', 3),
            adj_matrix=norm_adj_matrix,
            K=kwargs.get('K', 3),
            d_state=kwargs.get('d_state', 16)
        )
        
        self.input_proj = nn.Linear(self.input_dim, self.model_args.d_model)
        self.st_layers = nn.ModuleList([ResidualBlock(self.model_args) for _ in range(self.model_args.n_layer)])
        self.output_proj = nn.Linear(self.model_args.d_model, self.out_steps)

    def forward(self, x_sequence):
        # x_sequence shape: (B, L, N, F_in)
        x = self.input_proj(x_sequence) # -> (B, L, N, D_model)
        for layer in self.st_layers:
            x = layer(x) # -> (B, L, N, D_model)
            
        prediction = self.output_proj(x[:, -1, :, :]) # Use last step -> (B, N, H)
        return prediction.permute(0, 2, 1) # -> (B, H, N)