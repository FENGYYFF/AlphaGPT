"""
Rolling Factor Optimizer
"""
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from typing import Tuple
from loguru import logger

from .config import config
from .factor_optimizer import FactorOptimizer

class RollingFactorOptimizer:
    """
    滚动因子权重优化器 (Rolling / Walk-Forward Optimization)
    
    定期根据过去一段时间的表现重新优化因子权重，以适应市场风格切换。
    """
    
    def __init__(self, lookback: int = 252, rebalance_period: int = 20, iterations: int = 500):
        """
        Args:
            lookback: 回溯窗口长度 (天)
            rebalance_period: 调仓/再平衡周期 (天)
            iterations:每次优化的迭代次数
        """
        self.lookback = lookback
        self.rebalance_period = rebalance_period
        self.inner_optimizer = FactorOptimizer(iterations=iterations)
        
    def optimize(
        self,
        factor_matrix: torch.Tensor,
        target_ret: torch.Tensor,
        start_idx: int = 0
    ) -> Tuple[torch.Tensor, pd.DataFrame]:
        """
        执行滚动优化
        
        Args:
            factor_matrix: (T, N) 因子矩阵
            target_ret: (T,) 目标收益率
            start_idx: 开始滚动的索引 (通常是 train_split)
            
        Returns:
            combined_signal: (T,) 组合后的信号序列
            weights_df: (T, N) 权重序列 DataFrame
        """
        T, N = factor_matrix.shape
        device = factor_matrix.device
        
        # 初始化权重矩阵 (T, N)
        # 默认均分，直到首次优化
        weights_matrix = torch.ones((T, N), device=device) / N
        combined_signal = torch.zeros(T, device=device)
        
        # 确保 start_idx 至少有 lookback 那么长
        current_step = max(start_idx, self.lookback)
        
        logger.info(f"🔄 开始滚动优化: Lookback={self.lookback}, Rebalance={self.rebalance_period}")
        
        # 进度条
        pbar = tqdm(range(current_step, T, self.rebalance_period))
        
        last_weights = weights_matrix[0] # Initial weights
        
        for t in pbar:
            # 定义训练窗口 [t-lookback : t]
            train_start = t - self.lookback
            train_end = t
            
            train_factors = factor_matrix[train_start:train_end]
            train_ret = target_ret[train_start:train_end]
            
            # 执行优化
            # 注意: FactorOptimizer 默认 assume 全部数据用于训练，所以 split 设为 len
            try:
                best_weights, score = self.inner_optimizer.optimize(
                    factor_matrix=train_factors,
                    target_ret=train_ret,
                    train_split=len(train_factors) # 全部用于训练
                )
                last_weights = best_weights
                
                pbar.set_description(f"T={t} | Sortino={score:.2f}")
                
            except Exception as e:
                logger.warning(f"Optimization failed at step {t}: {e}")
                # Keep last weights
            
            # 应用权重到未来一段时间 [t : t + rebalance]
            apply_end = min(t + self.rebalance_period, T)
            
            # 填充权重矩阵
            # 注意: 这里不支持 batch assignment for repeating rows easily in pure torch without loop or repeat
            # 简单起见，我们对每一行赋值，或者使用 repeat
            # weights_matrix[t:apply_end] = last_weights # This broadcasting works in PyTorch
            weights_matrix[t:apply_end] = last_weights
            
        
        # 计算全量组合信号 (Element-wise multiplication and sum)
        # Signal_t = sum(Factor_ti * Weight_ti)
        combined_signal = (factor_matrix * weights_matrix).sum(dim=1)
        
        # 转换为 DataFrame 方便分析
        weights_df = pd.DataFrame(
            weights_matrix.cpu().numpy(),
            columns=[f"Factor_{i+1}" for i in range(N)]
        )
        
        return combined_signal, weights_df
