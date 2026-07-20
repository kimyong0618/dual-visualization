
from __future__ import annotations

from pathlib import Path
import sys

import torch

TRI_MAMBA_ROOT = Path(__file__).resolve().parents[1]
if str(TRI_MAMBA_ROOT) not in sys.path:
    sys.path.insert(0, str(TRI_MAMBA_ROOT))

from forecasting.models.tri_mamba import Tri_Mamba_Adapter as Tri_Mamba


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
):
    if model_type != "Tri_Mamba":
        raise ValueError(f"Only Tri_Mamba is available in the runtime package: {model_type}")
    return Tri_Mamba(
        num_nodes=num_nodes,
        input_dim=input_dim,
        lookback_window=lookback_window,
        horizon=horizon,
        adj_matrix=adj_matrix.to(device),
        d_model=d_model,
        n_layer=n_layer,
        d_state=d_state,
        num_heads=num_heads,
    ).to(device)
