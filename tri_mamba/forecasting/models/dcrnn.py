# forecasting/models/dcrnn.py
import numpy as np
import torch
import torch.nn as nn
import logging

# 导入我们刚刚创建的 DCGRUCell
from .dcrnn_cell import DCGRUCell

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

class Seq2SeqAttrs:
    def __init__(self, adj_mx, **model_kwargs):
        self.adj_mx = adj_mx
        self.max_diffusion_step = int(model_kwargs.get('max_diffusion_step', 2))
        self.cl_decay_steps = int(model_kwargs.get('cl_decay_steps', 1000))
        self.filter_type = model_kwargs.get('filter_type', 'laplacian')
        self.num_nodes = int(model_kwargs.get('num_nodes', 1))
        self.num_rnn_layers = int(model_kwargs.get('num_layers', 1)) # 修正: 统一使用 num_layers
        self.rnn_units = int(model_kwargs.get('rnn_units'))
        self.hidden_state_size = self.num_nodes * self.rnn_units

# ============================ 修正后的模型代码 ============================

class EncoderModel(nn.Module, Seq2SeqAttrs):
    def __init__(self, adj_mx, **model_kwargs):
        nn.Module.__init__(self)
        Seq2SeqAttrs.__init__(self, adj_mx, **model_kwargs)
        self.input_dim = int(model_kwargs.get('input_dim', 1))
        self.seq_len = int(model_kwargs.get('seq_len'))
        
        self.dcgru_layers = nn.ModuleList()
        # 修正：为每一层提供正确的输入维度
        # 第1层
        self.dcgru_layers.append(DCGRUCell(self.rnn_units, adj_mx, self.max_diffusion_step, self.num_nodes,
                                           input_dim=self.input_dim, filter_type=self.filter_type))
        # 后续层
        for _ in range(self.num_rnn_layers - 1):
            self.dcgru_layers.append(DCGRUCell(self.rnn_units, adj_mx, self.max_diffusion_step, self.num_nodes,
                                               input_dim=self.rnn_units, filter_type=self.filter_type))

    def forward(self, inputs, hidden_state=None):
        batch_size, _ = inputs.size()
        if hidden_state is None:
            hidden_state = torch.zeros((self.num_rnn_layers, batch_size, self.hidden_state_size), device=device)
        
        hidden_states = []
        output = inputs
        for layer_num, dcgru_layer in enumerate(self.dcgru_layers):
            next_hidden_state = dcgru_layer(output, hidden_state[layer_num])
            hidden_states.append(next_hidden_state)
            output = next_hidden_state # 上一层的输出是下一层的输入

        return output, torch.stack(hidden_states)


class DecoderModel(nn.Module, Seq2SeqAttrs):
    def __init__(self, adj_mx, **model_kwargs):
        nn.Module.__init__(self)
        Seq2SeqAttrs.__init__(self, adj_mx, **model_kwargs)
        self.output_dim = int(model_kwargs.get('output_dim', 1))
        self.horizon = int(model_kwargs.get('horizon', 1))
        self.projection_layer = nn.Linear(self.rnn_units, self.output_dim)
        
        self.dcgru_layers = nn.ModuleList()
        # 修正：为每一层提供正确的输入维度
        # 第1层，输入来自 go_symbol 或上一时间步的输出，维度是 output_dim
        self.dcgru_layers.append(DCGRUCell(self.rnn_units, adj_mx, self.max_diffusion_step, self.num_nodes,
                                           input_dim=self.output_dim, filter_type=self.filter_type))
        # 后续层
        for _ in range(self.num_rnn_layers - 1):
            self.dcgru_layers.append(DCGRUCell(self.rnn_units, adj_mx, self.max_diffusion_step, self.num_nodes,
                                               input_dim=self.rnn_units, filter_type=self.filter_type))

    def forward(self, inputs, hidden_state=None):
        hidden_states = []
        output = inputs
        for layer_num, dcgru_layer in enumerate(self.dcgru_layers):
            next_hidden_state = dcgru_layer(output, hidden_state[layer_num])
            hidden_states.append(next_hidden_state)
            output = next_hidden_state

        projected = self.projection_layer(output.view(-1, self.num_nodes, self.rnn_units))
        output = projected.view(-1, self.num_nodes * self.output_dim)
        return output, torch.stack(hidden_states)


class DCRNNModel(nn.Module, Seq2SeqAttrs):
    def __init__(self, adj_mx, logger, **model_kwargs):
        super().__init__()
        Seq2SeqAttrs.__init__(self, adj_mx, **model_kwargs)
        self.encoder_model = EncoderModel(adj_mx, **model_kwargs)
        self.decoder_model = DecoderModel(adj_mx, **model_kwargs)
        self.cl_decay_steps = int(model_kwargs.get('cl_decay_steps', 1000))
        self.use_curriculum_learning = bool(model_kwargs.get('use_curriculum_learning', False))
        self._logger = logger if logger is not None else logging.getLogger(__name__)

    def _compute_sampling_threshold(self, batches_seen):
        return self.cl_decay_steps / (self.cl_decay_steps + np.exp(batches_seen / self.cl_decay_steps))

    def encoder(self, inputs):
        encoder_hidden_state = None
        for t in range(self.encoder_model.seq_len):
            _, encoder_hidden_state = self.encoder_model(inputs[t], encoder_hidden_state)
        return encoder_hidden_state

    def decoder(self, encoder_hidden_state, labels=None, batches_seen=None):
        batch_size = encoder_hidden_state.size(1)
        go_symbol = torch.zeros((batch_size, self.num_nodes * self.decoder_model.output_dim), device=device)
        decoder_hidden_state = encoder_hidden_state
        decoder_input = go_symbol
        outputs = []

        for t in range(self.decoder_model.horizon):
            decoder_output, decoder_hidden_state = self.decoder_model(decoder_input, decoder_hidden_state)
            decoder_input = decoder_output
            outputs.append(decoder_output)
            if self.training and self.use_curriculum_learning:
                c = np.random.uniform(0, 1)
                if c < self._compute_sampling_threshold(batches_seen):
                    decoder_input = labels[t]
        outputs = torch.stack(outputs)
        return outputs

    def forward(self, inputs, labels=None, batches_seen=None):
        encoder_hidden_state = self.encoder(inputs)
        # self._logger.debug("Encoder complete, starting decoder")
        outputs = self.decoder(encoder_hidden_state, labels, batches_seen=batches_seen)
        # self._logger.debug("Decoder complete")
        if batches_seen is not None and batches_seen == 0:
            self._logger.info("Total trainable parameters {}".format(count_parameters(self)))
        return outputs

# ============================ 适配器 (无需修改) ============================
class DCRNN(nn.Module):
    def __init__(self, logger, **kwargs):
        super().__init__()
        model_kwargs = {
            'adj_matrix': kwargs['adj_matrix'],
            'num_nodes': kwargs['num_nodes'],
            'input_dim': kwargs['input_dim'],
            'output_dim': kwargs.get('output_dim', 1),
            'horizon': kwargs['horizon'],
            'rnn_units': kwargs.get('hidden_dim', 64),
            'num_layers': kwargs.get('num_layers', 2),
            'seq_len': kwargs.get('lookback_window', 12),
            'max_diffusion_step': kwargs.get('max_diffusion_step', 2),
            'cl_decay_steps': kwargs.get('cl_decay_steps', 2000),
            'use_curriculum_learning': kwargs.get('use_curriculum_learning', False),
            'filter_type': 'dual_random_walk'
        }
        
        self.dcrnn_model = DCRNNModel(adj_mx=model_kwargs['adj_matrix'], logger=logger, **model_kwargs)
        self.horizon = model_kwargs['horizon']
        self.num_nodes = model_kwargs['num_nodes']
        self.output_dim = model_kwargs['output_dim']
        self.batches_seen = 0

    def forward(self, x_sequence, y_labels=None, batches_seen=None):
        """
        这个 forward 方法接收我们 Runner 传来的数据,
        并将其转换成 DCRNNModel 需要的格式.
        
        :param x_sequence: (Batch, Seq_Len, Num_Nodes, Features)
        :param y_labels: (Batch, Horizon, Num_Nodes) [可选, 训练时传入]
        :return: (Batch, Horizon, Num_Nodes)
        """
        batch_size, seq_len, _, _ = x_sequence.shape
        
        # 1. 转换输入 x_sequence 的形状
        inputs = x_sequence.permute(1, 0, 2, 3)
        inputs = inputs.reshape(seq_len, batch_size, -1)
        
        # 2. 转换标签 y_labels 的形状 (如果使用课程学习)
        labels = None
        if y_labels is not None:
            # ========================= 这是本次的核心修复 =========================
            # DCRNN 内部需要 (Horizon, Batch, Num_Nodes * Features)
            # 我们传入的 y_labels (即 batch_y) 是一个 3D 张量: (Batch, Horizon, Num_Nodes)
            # 我们需要将其置换为 (Horizon, Batch, Num_Nodes)
            
            # 应用一个正确的三维置换操作
            labels = y_labels.permute(1, 0, 2) 
            
            # 因为 DCRNN 的 output_dim 是 1，所以 (H, B, N) 的形状就等价于 (H, B, N*1)，
            # 无需再进行 reshape 操作。
            # ====================================================================
            
        # 3. 调用真正的DCRNN模型
        current_batches_seen = self.batches_seen if batches_seen is None else batches_seen
        outputs = self.dcrnn_model(inputs, labels, current_batches_seen)
        if self.training:
            self.batches_seen += 1

        # 4. 转换输出的形状以匹配我们框架的损失函数
        outputs = outputs.permute(1, 0, 2)
        outputs = outputs.reshape(batch_size, self.horizon, self.num_nodes, self.output_dim).squeeze(-1)
        return outputs