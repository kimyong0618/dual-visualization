import torch
import torch.nn as nn
import torch.nn.functional as F

class GCNLayer(nn.Module):
    """ 简单的GCN层 """
    def __init__(self, in_features, out_features):
        super(GCNLayer, self).__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)

    def forward(self, x, adj):
        support = self.linear(x)
        output = torch.sparse.mm(adj, support) if adj.is_sparse else torch.matmul(adj, support)
        return output

class SpatioTemporalForecaster(nn.Module):
    """ GCN+LSTM 时空预测模型 (支持多步预测) """
    def __init__(self, num_nodes, per_node_feature_dim, gcn_hidden_dim, lstm_hidden_dim, lstm_num_layers, prediction_horizon, device, adj_matrix):
        super(SpatioTemporalForecaster, self).__init__()
        self.num_nodes = num_nodes
        self.device = device
        self.lstm_input_dim = gcn_hidden_dim
        self.prediction_horizon = prediction_horizon

        self.gcn = GCNLayer(per_node_feature_dim, gcn_hidden_dim)
        self.lstm = nn.LSTM(self.lstm_input_dim, lstm_hidden_dim, lstm_num_layers, batch_first=True)
        self.fc_out = nn.Linear(lstm_hidden_dim, self.prediction_horizon)

        self.adj = self._normalize_adj(adj_matrix.float()).to(device)

    def _normalize_adj(self, adj):
        adj_self_loops = adj + torch.eye(adj.size(0)).to(adj.device)
        row_sum = adj_self_loops.sum(1)
        d_inv_sqrt = torch.pow(row_sum, -0.5).flatten()
        d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.
        d_mat_inv_sqrt = torch.diag(d_inv_sqrt)
        normalized_adj = torch.mm(torch.mm(d_mat_inv_sqrt, adj_self_loops), d_mat_inv_sqrt)
        return normalized_adj

    def forward(self, x_sequence):
        # x_sequence 形状: (batch_size, lookback_window, num_nodes, per_node_feature_dim)
        batch_size, lookback_window, _, _ = x_sequence.shape
        
        # ========================== 开始: 修改部分 ==========================
        # 为了效率，对批次维度上的 GCN 计算进行向量化
        gcn_outputs_over_time = []
        for t in range(lookback_window):
            # x_t 形状: (batch_size, num_nodes, per_node_feature_dim)
            x_t = x_sequence[:, t, :, :]
            
            # 跨批次应用线性层
            # support 形状: (batch_size, num_nodes, gcn_hidden_dim)
            support = self.gcn.linear(x_t)
            
            # 使用爱因斯坦求和约定执行批处理化的图卷积
            # self.adj 是 (N, N), support 是 (B, N, F_out) -> gcn_out_t 是 (B, N, F_out)
            gcn_out_t = torch.einsum("nm,bmf->bnf", self.adj, support)
            
            gcn_out_t_activated = F.relu(gcn_out_t)
            gcn_outputs_over_time.append(gcn_out_t_activated)

        # lstm_input_sequence 形状: (batch_size, lookback_window, num_nodes, gcn_hidden_dim)
        lstm_input_sequence = torch.stack(gcn_outputs_over_time, dim=1)
        # =========================== 结束: 修改部分 ===========================
        
        # 为 LSTM 重塑输入：将每个节点的时间序列视为一个独立的序列
        # 这部分的逻辑原本就是正确的。
        lstm_input_reshaped = lstm_input_sequence.permute(0, 2, 1, 3).reshape(
            batch_size * self.num_nodes, lookback_window, self.lstm_input_dim
        )
        
        h0 = torch.zeros(self.lstm.num_layers, batch_size * self.num_nodes, self.lstm.hidden_size).to(self.device)
        c0 = torch.zeros(self.lstm.num_layers, batch_size * self.num_nodes, self.lstm.hidden_size).to(self.device)
        
        lstm_out, _ = self.lstm(lstm_input_reshaped, (h0, c0))
        
        # 获取最后一个时间步的输出
        last_time_step_lstm_out = lstm_out[:, -1, :]
        
        # 通过最后的线性全连接层
        predictions_flat = self.fc_out(last_time_step_lstm_out)
        
        # 将输出重塑回 (batch_size, horizon, num_nodes)
        predictions_reshaped = predictions_flat.reshape(batch_size, self.num_nodes, self.prediction_horizon)
        predictions = predictions_reshaped.permute(0, 2, 1)
        
        return predictions