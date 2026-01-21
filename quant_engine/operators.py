import torch
import torch.nn.functional as F

# JIT compilation for performance
# Note: Complex rolling operations might be harder to JIT fully, but basic ones are fine.

def _rolling_window(x: torch.Tensor, window: int):
    """
    Create rolling window view of 1D tensor
    Returns: (N, window)
    """
    if x.dim() != 1:
        raise ValueError("Input must be 1D tensor")
    if len(x) < window:
        # Pad with nan or handle error
        return torch.full((len(x), window), float('nan'), device=x.device)
    
    # unfold: dimension, size, step
    # resulting shape: (len - window + 1, window)
    # We want to maintain original length, padding with NaNs at the beginning
    rolled = x.unfold(0, window, 1)
    
    # Pad simple way:
    pad_size = window - 1
    # Create padding: (pad_size, window) - this is tricky because the "window" dimension contents 
    # for the first few elements are partial. 
    # Simplest approach for factors: Just pad the OUTPUT with NaNs at the start.
    # The output of aggregation is (len - window + 1). We prepend (window-1) NaNs.
    return rolled

def TS_SUM(x: torch.Tensor, window: int = 10) -> torch.Tensor:
    if len(x) < window: return torch.full_like(x, float('nan'))
    # Use 1D convolution for speed
    kernel = torch.ones(1, 1, window, device=x.device)
    # Pad to keep size same: padding on left = window - 1
    x_padded = F.pad(x.view(1, 1, -1), (window - 1, 0))
    return F.conv1d(x_padded, kernel).squeeze()

def SMA(x: torch.Tensor, window: int = 10) -> torch.Tensor:
    return TS_SUM(x, window) / window

def STD(x: torch.Tensor, window: int = 10) -> torch.Tensor:
    if len(x) < window: return torch.full_like(x, float('nan'))
    
    # E[X^2] - (E[X])^2 way is unstable, but fast.
    # Better: unfold
    rolled = x.unfold(0, window, 1) # (T-W+1, W)
    std = rolled.std(dim=1, unbiased=True) # (T-W+1)
    # Pad beginning
    pad = torch.full((window - 1,), float('nan'), device=x.device)
    return torch.cat([pad, std])

def DELTA(x: torch.Tensor, period: int = 1) -> torch.Tensor:
    res = torch.full_like(x, float('nan'))
    if len(x) > period:
        res[period:] = x[period:] - x[:-period]
    return res

def DELAY(x: torch.Tensor, period: int = 1) -> torch.Tensor:
    res = torch.full_like(x, float('nan'))
    if len(x) > period:
        res[period:] = x[:-period]
    return res

def ABS(x: torch.Tensor) -> torch.Tensor:
    return torch.abs(x)

def LOG(x: torch.Tensor) -> torch.Tensor:
    return torch.log(torch.abs(x) + 1e-6) # Protect against 0/neg

def SIGN(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x)

def MAX(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.maximum(x, y)

def MIN(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.minimum(x, y)

# Advanced Alpha101 Operators

def CORR(x: torch.Tensor, y: torch.Tensor, window: int = 10) -> torch.Tensor:
    if len(x) < window: return torch.full_like(x, float('nan'))
    
    x_rolled = torch.nan_to_num(x.unfold(0, window, 1))
    y_rolled = torch.nan_to_num(y.unfold(0, window, 1))
    
    # Calculate correlation manually on last dim
    x_mean = x_rolled.mean(dim=1, keepdim=True)
    y_mean = y_rolled.mean(dim=1, keepdim=True)
    
    vx = x_rolled - x_mean
    vy = y_rolled - y_mean
    
    cost = (vx * vy).sum(dim=1)
    
    x_std = torch.sqrt((vx ** 2).sum(dim=1))
    y_std = torch.sqrt((vy ** 2).sum(dim=1))
    
    # Check for zero std
    denom = x_std * y_std
    denom = torch.where(denom < 1e-6, torch.ones_like(denom) * 1e-6, denom)

    corr = cost / denom
    
    pad = torch.full((window - 1,), float('nan'), device=x.device)
    return torch.cat([pad, corr])

def COV(x: torch.Tensor, y: torch.Tensor, window: int = 10) -> torch.Tensor:
    if len(x) < window: return torch.full_like(x, float('nan'))
    
    # Handle NaNs in input
    x_rolled = torch.nan_to_num(x.unfold(0, window, 1))
    y_rolled = torch.nan_to_num(y.unfold(0, window, 1))
    
    x_mean = x_rolled.mean(dim=1, keepdim=True)
    y_mean = y_rolled.mean(dim=1, keepdim=True)
    
    vx = x_rolled - x_mean
    vy = y_rolled - y_mean
    
    cov = (vx * vy).mean(dim=1) * (window / (window - 1)) # Unbiased estimate
    
    pad = torch.full((window - 1,), float('nan'), device=x.device)
    return torch.cat([pad, cov])

def TS_RANK(x: torch.Tensor, window: int = 10) -> torch.Tensor:
    if len(x) < window: return torch.full_like(x, float('nan'))
    
    rolled = x.unfold(0, window, 1) # (T-W+1, W)
    
    # We want the rank of the LAST element in the window relative to the window
    # argsort gives indices of sorted elements. 
    # We want rank of logic. 
    # Method 'ordinal': 
    # Just count how many elements are <= last element
    last_vals = rolled[:, -1].unsqueeze(1)
    ranks = (rolled <= last_vals).sum(dim=1).float()
    
    # Normalize to [0, 1] or similar? Alpha101 usually just uses raw rank or normalized? 
    # Alpha101 code: rankdata(x)[-1]  -> returns 1-based rank.
    # We might return normalized rank maybe?
    # Let's return raw rank first, or normalized? The formulas usually rank(x) is normalized.
    # usually TS_RANK is normalized? 
    # Let's follow alphas101.py: rolling_rank uses rankdata(method='min')[-1]. 
    # rankdata returns 1..N.
    # So we return 1..window
    
    pad = torch.full((window - 1,), float('nan'), device=x.device)
    return torch.cat([pad, ranks])

def RANK(x: torch.Tensor) -> torch.Tensor:
    """
    Cross-sectional rank.
    Since we are single-stock (time-series only), this operator is degenerate (rank of 1 item is always 1).
    However, for compatibility, we might implement it as 'Identity' or 'Zero' or maybe Rolling Rank over all history (not standard)?
    
    In Alpha101, RANK is CRITICAL for cross-sectional alpha.
    If we are purely specific-stock mining, RANK(close) is meaningless.
    
    BUT, if we want to mimic the formula structure, maybe we replace RANK with Normalized Value?
    Or, since we only have one stock, maybe we just ignore it (Identity)?
    
    Let's return Identity for now, with a warning in mind.
    """
    return x # Identity for single stock time-series

def DECAY_LINEAR(x: torch.Tensor, window: int = 10) -> torch.Tensor:
    if len(x) < window: return torch.full_like(x, float('nan'))
    
    rolled = x.unfold(0, window, 1)
    weights = torch.arange(1, window + 1, device=x.device, dtype=torch.float)
    weights = weights / weights.sum()
    
    res = (rolled * weights).sum(dim=1)
    
    pad = torch.full((window - 1,), float('nan'), device=x.device)
    return torch.cat([pad, res])

def TS_MIN(x: torch.Tensor, window: int = 10) -> torch.Tensor:
    if len(x) < window: return torch.full_like(x, float('nan'))
    rolled = x.unfold(0, window, 1)
    res = rolled.min(dim=1)[0]
    pad = torch.full((window - 1,), float('nan'), device=x.device)
    return torch.cat([pad, res])

def TS_MAX(x: torch.Tensor, window: int = 10) -> torch.Tensor:
    if len(x) < window: return torch.full_like(x, float('nan'))
    rolled = x.unfold(0, window, 1)
    res = rolled.max(dim=1)[0]
    pad = torch.full((window - 1,), float('nan'), device=x.device)
    return torch.cat([pad, res])

def TS_ARGMAX(x: torch.Tensor, window: int = 10) -> torch.Tensor:
    if len(x) < window: return torch.full_like(x, float('nan'))
    rolled = x.unfold(0, window, 1)
    # argmax gives index in [0, window-1]. 
    # Alpha101 `ts_argmax` usually returns 'which day' occurred on. 
    # Usually 1-based index from start of window? Or distance from end?
    # Alpha101.py: df.rolling(window).apply(np.argmax) + 1  -> 1 based index.
    res = rolled.argmax(dim=1).float() + 1
    pad = torch.full((window - 1,), float('nan'), device=x.device)
    return torch.cat([pad, res])

def TS_ARGMIN(x: torch.Tensor, window: int = 10) -> torch.Tensor:
    if len(x) < window: return torch.full_like(x, float('nan'))
    rolled = x.unfold(0, window, 1)
    res = rolled.argmin(dim=1).float() + 1
    pad = torch.full((window - 1,), float('nan'), device=x.device)
    return torch.cat([pad, res])
    
def PRODUCT(x: torch.Tensor, window: int = 10) -> torch.Tensor:
    if len(x) < window: return torch.full_like(x, float('nan'))
    rolled = x.unfold(0, window, 1)
    res = rolled.prod(dim=1)
    pad = torch.full((window - 1,), float('nan'), device=x.device)
    return torch.cat([pad, res])

# Logic Operators
def GT(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return (x > y).float()

def LT(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return (x < y).float()

def EQ(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return (x == y).float()

def AND(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return ((x > 0.5) & (y > 0.5)).float()

def OR(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return ((x > 0.5) | (y > 0.5)).float()

def IF(cond: torch.Tensor, true_val: torch.Tensor, false_val: torch.Tensor) -> torch.Tensor:
    return torch.where(cond > 0.5, true_val, false_val)

# ========== Config Table for Miner ==========
# Format: (TokenID_Offset, Function, Arity)
# TokenID starts after Features (e.g. 5 features -> ID 5)
OP_NAMES = [
    "+", "-", "*", "/", 
    "SMA5", "SMA10", "SMA20", "SMA60", 
    "STD5", "STD10", "STD20",
    "DELTA1", "DELTA5", 
    "DELAY1", "DELAY5",
    "CORR5", "CORR10", "CORR20",
    "COV5", "COV10",
    "TS_RANK5", "TS_RANK10",
    "TS_MAX5", "TS_MAX10", "TS_MIN5", "TS_MIN10",
    "ABS", "LOG", "SIGN", "MAX", "MIN", "NEG", "INV",
    "GT", "LT", "EQ", "AND", "OR", "IF"
]

NUM_OPS = len(OP_NAMES)

# Helper to create config
# We map simple operations to functions capable of handling them
def _add(a, b): return a + b
def _sub(a, b): return a - b
def _mul(a, b): return a * b
def _div(a, b): return a / (b + 1e-6)
def _neg(a): return -a
def _inv(a): return 1.0 / (a + 1e-6)

# Specific window wrappers
def _sma_5(x): return SMA(x, 5)
def _sma_10(x): return SMA(x, 10)
def _sma_20(x): return SMA(x, 20)
def _sma_60(x): return SMA(x, 60)

def _std_5(x): return STD(x, 5)
def _std_10(x): return STD(x, 10)
def _std_20(x): return STD(x, 20)

def _delta_1(x): return DELTA(x, 1)
def _delta_5(x): return DELTA(x, 5)

def _delay_1(x): return DELAY(x, 1)
def _delay_5(x): return DELAY(x, 5)

def _corr_5(x, y): return CORR(x, y, 5)
def _corr_10(x, y): return CORR(x, y, 10)
def _corr_20(x, y): return CORR(x, y, 20)

def _cov_5(x, y): return COV(x, y, 5)
def _cov_10(x, y): return COV(x, y, 10)

def _ts_rank_5(x): return TS_RANK(x, 5)
def _ts_rank_10(x): return TS_RANK(x, 10)

def _ts_max_5(x): return TS_MAX(x, 5)
def _ts_max_10(x): return TS_MAX(x, 10)

def _ts_min_5(x): return TS_MIN(x, 5)
def _ts_min_10(x): return TS_MIN(x, 10)


OPS_CONFIG = [
    # Basic Math (Arity 2)
    ("ADD", _add, 2),
    ("SUB", _sub, 2),
    ("MUL", _mul, 2),
    ("DIV", _div, 2),
    
    # TS Operators (Arity 1)
    ("SMA5", _sma_5, 1),
    ("SMA10", _sma_10, 1),
    ("SMA20", _sma_20, 1),
    ("SMA60", _sma_60, 1),
    
    ("STD5", _std_5, 1),
    ("STD10", _std_10, 1),
    ("STD20", _std_20, 1),
    
    ("DELTA1", _delta_1, 1),
    ("DELTA5", _delta_5, 1),
    
    ("DELAY1", _delay_1, 1),
    ("DELAY5", _delay_5, 1),
    
    # Alpha101 Core (Arity 2 for Corr/Cov)
    ("CORR5", _corr_5, 2),
    ("CORR10", _corr_10, 2),
    ("CORR20", _corr_20, 2),
    
    ("COV5", _cov_5, 2),
    ("COV10", _cov_10, 2),
    
    # TS Rank (Arity 1)
    ("TS_RANK5", _ts_rank_5, 1),
    ("TS_RANK10", _ts_rank_10, 1),
    
    ("TS_MAX5", _ts_max_5, 1),
    ("TS_MAX10", _ts_max_10, 1),
    ("TS_MIN5", _ts_min_5, 1),
    ("TS_MIN10", _ts_min_10, 1),
    
    # Unary Math
    ("ABS", ABS, 1),
    ("LOG", LOG, 1),
    ("SIGN", SIGN, 1),
    
    # Element-wise Max/Min (Arity 2)
    ("MAX", MAX, 2),
    ("MIN", MIN, 2),
    
    ("NEG", _neg, 1),
    ("INV", _inv, 1),
    
    # Logic (Arity 2, IF is 3)
    ("GT", GT, 2),
    ("LT", LT, 2),
    ("EQ", EQ, 2),
    ("AND", AND, 2),
    ("OR", OR, 2),
    ("IF", IF, 3),
]

# Re-align OP_NAMES with OPS_CONFIG
OP_NAMES = [cfg[0] for cfg in OPS_CONFIG]
NUM_OPS = len(OP_NAMES)
