
from __future__ import annotations

import logging
from pathlib import Path
import sys

import torch

TRI_MAMBA_ROOT = Path(__file__).resolve().parents[1]
if str(TRI_MAMBA_ROOT) not in sys.path:
    sys.path.insert(0, str(TRI_MAMBA_ROOT))

from forecasting.models.dcrnn import DCRNN
from forecasting.models.lstm import LSTMForecaster
from forecasting.models.parallel_st_mamba import ParallelSTMamba_Adapter as PST_Mamba
from forecasting.models.staeformer import STAEformer_Adapter as STAEformer
from forecasting.models.stg_mamba import STG_Mamba_Adapter as STG_Mamba
from forecasting.models.stgcn_lstm import SpatioTemporalForecaster
from forecasting.models.tri_mamba import Tri_Mamba_Adapter as Tri_Mamba


PANYU_MODEL_CHOICES = [
    "Tri_Mamba",
    "LSTM",
    "STGCN_LSTM",
    "DCRNN",
    "STAEformer",
    "STG_Mamba",
    "PST_Mamba",
]


def build_model(
    model_type: str,
    num_nodes: int,
    input_dim: int,
    horizon: int,
    lookback_window: int,
    adj_matrix: torch.Tensor,
    device: torch.device,
    d_model: int = 64,
    n_layer: int = 3,
    d_state: int = 16,
    num_heads: int = 4,
    rnn_units: int = 64,
    num_rnn_layers: int = 2,
    gcn_hidden_dim: int = 64,
    gcn_K: int = 3,
    feed_forward_dim: int = 256,
    adaptive_embedding_dim: int = 8,
):
    kwargs = {
        "num_nodes": num_nodes,
        "input_dim": input_dim,
        "lookback_window": lookback_window,
        "horizon": horizon,
        "adj_matrix": adj_matrix.to(device),
        "d_model": d_model,
        "n_layer": n_layer,
        "num_layers": n_layer,
        "d_state": d_state,
        "K": gcn_K,
        "hidden_dim": rnn_units,
        "rnn_units": rnn_units,
        "num_rnn_layers": num_rnn_layers,
        "input_embedding_dim": d_model,
        "adaptive_embedding_dim": adaptive_embedding_dim,
        "feed_forward_dim": feed_forward_dim,
        "num_heads": num_heads,
        "output_dim": 1,
    }

    if model_type == "Tri_Mamba":
        model = Tri_Mamba(**kwargs)
    elif model_type == "PST_Mamba":
        model = PST_Mamba(**kwargs)
    elif model_type == "STG_Mamba":
        model = STG_Mamba(**kwargs)
    elif model_type == "STAEformer":
        model = STAEformer(**kwargs)
    elif model_type == "DCRNN":
        model = DCRNN(logger=logging.getLogger("panyu_dcrnn"), **kwargs)
    elif model_type == "STGCN_LSTM":
        model = SpatioTemporalForecaster(
            num_nodes=num_nodes,
            per_node_feature_dim=input_dim,
            gcn_hidden_dim=gcn_hidden_dim,
            lstm_hidden_dim=rnn_units,
            lstm_num_layers=num_rnn_layers,
            prediction_horizon=horizon,
            device=device,
            adj_matrix=adj_matrix.to(device),
        )
    elif model_type == "LSTM":
        model = LSTMForecaster(
            input_size=input_dim * num_nodes,
            hidden_size=rnn_units,
            num_layers=num_rnn_layers,
            output_size=num_nodes,
            prediction_horizon=horizon,
            device=device,
        )
    else:
        raise ValueError(f"Unsupported Panyu model_type: {model_type}")

    return model.to(device)
