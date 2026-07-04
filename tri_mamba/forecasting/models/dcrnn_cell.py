# forecasting/models/dcrnn_cell.py
import torch
import torch.nn as nn

class DiffusionGraphConv(nn.Module):
    """
    一个修正后且功能正确的扩散图卷积层
    """
    def __init__(self, supports, input_dim, hid_dim, num_nodes, max_diffusion_step, output_dim):
        super(DiffusionGraphConv, self).__init__()
        self._max_diffusion_step = max_diffusion_step
        # 接收一个张量列表，然后堆叠并注册为 buffer
        self.register_buffer("supports", torch.stack(supports, dim=0))
        self.output_dim = output_dim
        
        num_filters = len(supports) * self._max_diffusion_step
        input_size_after_diffusion = (input_dim + hid_dim) * num_filters
        
        self.weight = nn.Parameter(torch.FloatTensor(size=(input_size_after_diffusion, output_dim)))
        self.bias = nn.Parameter(torch.FloatTensor(size=(output_dim,)))
        
        nn.init.xavier_normal_(self.weight.data, gain=1.414)
        nn.init.constant_(self.bias.data, val=0.)

    def forward(self, x, state):
        # x: (B, N, F_in), state: (B, N, F_h)
        x_and_state = torch.cat([x, state], dim=2)
        
        diffusion_results = []
        
        for support in self.supports:
            x_support = x_and_state
            for k in range(self._max_diffusion_step):
                diffusion_results.append(x_support)
                x_support = torch.einsum("nm,bmf->bnf", support, x_support)

        x_diffusion = torch.cat(diffusion_results, dim=-1)
        
        output = torch.einsum('bnf,fo->bno', x_diffusion, self.weight) + self.bias
        
        return output


class DCGRUCell(nn.Module):
    def __init__(self, rnn_units, adj_mx, max_diffusion_step, num_nodes, input_dim, nonlinearity='tanh', filter_type='laplacian'):
        super(DCGRUCell, self).__init__()
        self._rnn_units = rnn_units
        self._num_nodes = num_nodes
        self._filter_type = filter_type
        
        # ========================= 这是本次的核心修复 =========================
        # _calculate_supports 现在返回一个列表，我们直接用这个列表初始化DCONV
        self._supports = self._calculate_supports(adj_mx, filter_type)
        # ====================================================================

        self.dconv_gate = DiffusionGraphConv(self._supports, input_dim, rnn_units, num_nodes, max_diffusion_step, rnn_units * 2)
        self.dconv_candidate = DiffusionGraphConv(self._supports, input_dim, rnn_units, num_nodes, max_diffusion_step, rnn_units)
        
        if nonlinearity == 'tanh':
            self.nonlinearity = torch.tanh
        elif nonlinearity == 'relu':
            self.nonlinearity = torch.relu
        else:
            raise ValueError("Unsupported nonlinearity")

    @staticmethod
    def _calculate_supports(adj_mx, filter_type):
        if filter_type == "laplacian":
            supports = [DCGRUCell.sym_norm_adj(adj_mx)]
        elif filter_type == "random_walk":
            supports = [DCGRUCell.asym_norm_adj(adj_mx)]
        elif filter_type == "dual_random_walk":
            supports = [DCGRUCell.asym_norm_adj(adj_mx), DCGRUCell.asym_norm_adj(adj_mx.T)]
        else:
            raise ValueError("Unsupported filter type")
        
        # ========================= 这是本次的核心修复 =========================
        # 移除这里的 torch.stack，直接返回张量列表
        return supports
        # ====================================================================

    @staticmethod
    def sym_norm_adj(adj):
        adj = adj + torch.eye(adj.shape[0], device=adj.device)
        d = torch.pow(adj.sum(1), -0.5)
        d[torch.isinf(d)] = 0.
        d_diag = torch.diag(d)
        return d_diag @ adj @ d_diag

    @staticmethod
    def asym_norm_adj(adj):
        d = torch.pow(adj.sum(1), -1)
        d[torch.isinf(d)] = 0.
        d_diag = torch.diag(d)
        return d_diag @ adj

    def forward(self, x, h):
        # x: (B, N * F_in), h: (B, N * F_h)
        batch_size = x.shape[0]
        x = x.view(batch_size, self._num_nodes, -1) # -> (B, N, F_in)
        h = h.view(batch_size, self._num_nodes, -1) # -> (B, N, F_h)
        
        value = torch.sigmoid(self.dconv_gate(x, h))
        r, u = torch.split(value, self._rnn_units, dim=-1)
        
        c = self.dconv_candidate(x, r * h)
        c = self.nonlinearity(c)
            
        h_new = u * h + (1 - u) * c
        
        return h_new.view(batch_size, -1) # -> (B, N * F_h)