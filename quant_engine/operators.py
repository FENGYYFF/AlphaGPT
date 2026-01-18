"""
算子定义模块

定义因子公式中使用的所有算子（时序操作、数学运算等）
"""
import torch


# ========== 时序算子（使用 JIT 编译加速）==========

@torch.jit.script
def ts_delay(x: torch.Tensor, d: int) -> torch.Tensor:
    """时序延迟：返回 d 个周期前的值"""
    if d == 0:
        return x
    pad = torch.zeros((x.shape[0], d), device=x.device)
    return torch.cat([pad, x[:, :-d]], dim=1)


@torch.jit.script
def ts_delta(x: torch.Tensor, d: int) -> torch.Tensor:
    """时序差分：当前值 - d 周期前的值"""
    return x - ts_delay(x, d)


@torch.jit.script
def ts_zscore(x: torch.Tensor, d: int) -> torch.Tensor:
    """滚动 Z-Score 标准化"""
    if d <= 1:
        return torch.zeros_like(x)
    B, T = x.shape
    pad = torch.zeros((B, d - 1), device=x.device)
    x_pad = torch.cat([pad, x], dim=1)
    windows = x_pad.unfold(1, d, 1)
    mean = windows.mean(dim=-1)
    std = windows.std(dim=-1) + 1e-6
    return (x - mean) / std


@torch.jit.script
def ts_decay_linear(x: torch.Tensor, d: int) -> torch.Tensor:
    """线性衰减加权平均"""
    if d <= 1:
        return x
    B, T = x.shape
    pad = torch.zeros((B, d - 1), device=x.device)
    x_pad = torch.cat([pad, x], dim=1)
    windows = x_pad.unfold(1, d, 1)  # [B, T, d]
    w = torch.arange(1, d + 1, device=x.device, dtype=x.dtype)
    w = w / w.sum()
    return (windows * w).sum(dim=-1)


# ========== 算子配置表 ==========
# (算子名, 计算函数, 操作数个数)

OPS_CONFIG = [
    # 二元运算
    ('ADD', lambda x, y: x + y, 2),
    ('SUB', lambda x, y: x - y, 2),
    ('MUL', lambda x, y: x * y, 2),
    ('DIV', lambda x, y: x / (y + 1e-6 * torch.sign(y)), 2),  # 防止除零
    
    # 一元运算
    ('NEG', lambda x: -x, 1),
    ('ABS', lambda x: torch.abs(x), 1),
    ('SIGN', lambda x: torch.sign(x), 1),
    
    # 时序运算
    ('DELTA5', lambda x: ts_delta(x, 5), 1),
    ('MA20', lambda x: ts_decay_linear(x, 20), 1),
    ('STD20', lambda x: ts_zscore(x, 20), 1),
    ('TS_RANK20', lambda x: ts_zscore(x, 20), 1),  # 近似排名
]

# 算子名到索引的映射
OP_NAMES = [cfg[0] for cfg in OPS_CONFIG]

# 算子数量
NUM_OPS = len(OPS_CONFIG)
