import torch
import torch.nn as nn

class LSTMForecaster(nn.Module):
    """ 普通LSTM模型 (支持多步预测) """
    def __init__(self, input_size, hidden_size, num_layers, output_size, prediction_horizon, device):
        super(LSTMForecaster, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.device = device
        self.output_size = output_size
        self.prediction_horizon = prediction_horizon

        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.1 if num_layers > 1 else 0)
        self.fc = nn.Linear(hidden_size, output_size * prediction_horizon)

    def forward(self, x_sequence):
        # 原始输入 x_sequence 的形状: [batch_size, lookback_window, num_nodes, features_per_node]
        # LSTM 层期望的形状: [batch_size, sequence_length, total_features]

        # ========================== 开始: 修改部分 ==========================
        # 获取维度
        batch_size, lookback_window, _, _ = x_sequence.shape
        
        # 为 LSTM 重塑输入: 将节点和特征维度合并
        # 新形状: [batch_size, lookback_window, num_nodes * features_per_node]
        x_reshaped = x_sequence.reshape(batch_size, lookback_window, -1)
        
        # 初始化隐藏状态和细胞状态
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(self.device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(self.device)
        
        # 将重塑后的输入传递给 LSTM
        out, _ = self.lstm(x_reshaped, (h0, c0))
        # =========================== 结束: 修改部分 ===========================
        
        # 获取最后一个时间步的输出
        out = self.fc(out[:, -1, :])
        
        # 将输出重塑为 [batch_size, prediction_horizon, num_nodes]
        out = out.view(batch_size, self.prediction_horizon, self.output_size)
        
        return out