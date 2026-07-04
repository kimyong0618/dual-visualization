# forecasting/models/__init__.py

from .stgcn_lstm import SpatioTemporalForecaster
from .lstm import LSTMForecaster

try:
    from .dcrnn import DCRNN
except ImportError:
    pass

try:
    from .staeformer import STAEformer_Adapter as STAEformer
except ImportError:
    pass



# 新增对 STG_Mamba 的导入
try:
    from .stg_mamba import STG_Mamba_Adapter as STG_Mamba
except ImportError as e:
    print(f"Could not import STG_Mamba, error: {e}")
    pass

# GG_Mamba intentionally excluded from the Panyu training plan.
try:
    from .parallel_st_mamba import ParallelSTMamba_Adapter as PST_Mamba
except ImportError as e:
    print(f"Could not import PST_Mamba, error: {e}")
    pass

# ==================== PST-Mamba 变体(仅保留 Tri_Mamba) ====================
# Tri_Mamba: Triple-Branch Selective State Spaces (可解释三分支时空预测)
try:
    from .tri_mamba import Tri_Mamba_Adapter as Tri_Mamba
except ImportError as e:
    print(f"Could not import Tri_Mamba, error: {e}")
    pass