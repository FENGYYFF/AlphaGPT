"""
特征工程模块

从原始 OHLCV 数据计算技术特征（因子）
"""
import numpy as np
import pandas as pd
import torch
from typing import Dict, Tuple

from .config import config


# 特征名列表
FEATURE_NAMES = ['RET', 'RET5', 'VOL_CHG', 'V_RET', 'TREND']

# 特征数量
NUM_FEATURES = len(FEATURE_NAMES)


def robust_normalize(x: np.ndarray) -> np.ndarray:
    """
    鲁棒归一化：使用中位数和 MAD（中位数绝对偏差）
    
    比标准的均值-标准差更抗异常值
    """
    x = x.astype(np.float32)
    median = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - median)) + 1e-6
    result = (x - median) / mad
    return np.clip(result, -5, 5).astype(np.float32)


def compute_features(df: pd.DataFrame, device: torch.device = None) -> Tuple[torch.Tensor, Dict]:
    """
    从 DataFrame 计算所有特征
    
    Args:
        df: 包含 open, high, low, close, vol 列的 DataFrame
        device: PyTorch 设备
        
    Returns:
        feat_tensor: 特征张量 [num_features, time_steps]
        raw_data: 原始数据字典
    """
    if device is None:
        device = config.DEVICE
    
    # 确保数据类型正确
    for col in ['open', 'high', 'low', 'close', 'vol']:
        df[col] = pd.to_numeric(df[col], errors='coerce').ffill().bfill()
    
    close = df['close'].values.astype(np.float32)
    open_ = df['open'].values.astype(np.float32)
    high = df['high'].values.astype(np.float32)
    low = df['low'].values.astype(np.float32)
    vol = df['vol'].values.astype(np.float32)
    
    # ========== 计算因子 ==========
    
    # 1. 日收益率
    ret = np.zeros_like(close)
    ret[1:] = (close[1:] - close[:-1]) / (close[:-1] + 1e-6)
    
    # 2. 5日收益率
    ret5 = pd.Series(close).pct_change(5).fillna(0).values.astype(np.float32)
    
    # 3. 量能变化（相对 20 日均量）
    vol_ma = pd.Series(vol).rolling(20).mean().values
    vol_chg = np.zeros_like(vol)
    mask = vol_ma > 0
    vol_chg[mask] = vol[mask] / vol_ma[mask] - 1
    vol_chg = np.nan_to_num(vol_chg).astype(np.float32)
    
    # 4. 量价共振
    v_ret = (ret * (vol_chg + 1)).astype(np.float32)
    
    # 5. 趋势偏离（相对 60 日均线）
    ma60 = pd.Series(close).rolling(60).mean().values
    trend = np.zeros_like(close)
    mask = ma60 > 0
    trend[mask] = close[mask] / ma60[mask] - 1
    trend = np.nan_to_num(trend).astype(np.float32)
    
    # ========== 归一化并转换为张量 ==========
    
    feat_tensor = torch.stack([
        torch.from_numpy(robust_normalize(ret)).to(device),
        torch.from_numpy(robust_normalize(ret5)).to(device),
        torch.from_numpy(robust_normalize(vol_chg)).to(device),
        torch.from_numpy(robust_normalize(v_ret)).to(device),
        torch.from_numpy(robust_normalize(trend)).to(device),
    ])
    
    # 原始数据（用于回测）
    raw_data = {
        'open': torch.from_numpy(open_).to(device),
        'close': torch.from_numpy(close).to(device),
        'high': torch.from_numpy(high).to(device),
        'low': torch.from_numpy(low).to(device),
        'vol': torch.from_numpy(vol).to(device),
    }
    
    return feat_tensor, raw_data


def compute_target_returns(raw_data: Dict, device: torch.device = None) -> torch.Tensor:
    """
    计算目标收益率（Open-to-Open）
    
    T 日信号 -> T+1 开盘买入 -> T+2 开盘卖出
    """
    if device is None:
        device = config.DEVICE
        
    open_price = raw_data['open']
    open_t1 = torch.roll(open_price, -1)
    open_t2 = torch.roll(open_price, -2)
    
    target_ret = (open_t2 - open_t1) / (open_t1 + 1e-6)
    target_ret[-2:] = 0.0  # 最后两个无效
    
    return target_ret
