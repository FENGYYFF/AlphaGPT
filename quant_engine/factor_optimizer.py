"""
因子权重优化模块

使用梯度下降优化多因子组合权重
"""
import torch
import torch.nn as nn
import numpy as np
from typing import List, Tuple
from loguru import logger

from .config import config


class FactorOptimizer:
    """
    因子权重优化器
    
    使用可微分的 Sortino 指标，通过梯度下降优化因子组合权重
    """
    
    def __init__(
        self,
        learning_rate: float = 0.01,
        iterations: int = 1000,
        cost_rate: float = None
    ):
        """
        Args:
            learning_rate: 学习率
            iterations: 优化迭代次数
            cost_rate: 交易成本
        """
        self.lr = learning_rate
        self.iterations = iterations
        self.cost_rate = cost_rate or config.COST_RATE
        
    def optimize(
        self,
        factor_matrix: torch.Tensor,
        target_ret: torch.Tensor,
        train_split: int
    ) -> Tuple[torch.Tensor, float]:
        """
        优化因子权重
        
        Args:
            factor_matrix: (time_steps, num_factors) 因子矩阵
            target_ret: (time_steps,) 目标收益率
            train_split: 训练集长度
            
        Returns:
            weights: 最优权重
            best_sortino: 最佳 Sortino
        """
        num_factors = factor_matrix.shape[1]
        
        # 使用训练集
        train_factors = factor_matrix[:train_split]
        train_ret = target_ret[:train_split]
        
        # 处理 NaN
        train_factors = torch.nan_to_num(train_factors, nan=0.0)
        train_ret = torch.nan_to_num(train_ret, nan=0.0)
        
        # 可学习权重
        weights = nn.Parameter(torch.ones(num_factors, device=config.DEVICE) / num_factors)
        optimizer = torch.optim.Adam([weights], lr=self.lr)
        
        best_sortino = -10.0
        best_weights = weights.data.clone()
        
        logger.info(f"🔧 开始权重优化: {num_factors} 个因子, {self.iterations} 次迭代")
        
        for step in range(self.iterations):
            # 组合因子信号
            combined = (train_factors * weights).sum(dim=1)
            
            # 计算 Sortino（可微分版本）
            sortino = self._compute_sortino_differentiable(combined, train_ret)
            
            # 反向传播
            loss = -sortino  # 最大化 Sortino
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # 约束权重：非负 + 归一化
            with torch.no_grad():
                weights.clamp_(min=0.0)
                w_sum = weights.sum()
                if w_sum > 1e-6:
                    weights.div_(w_sum)
            
            # 记录最佳
            current_sortino = sortino.item()
            if current_sortino > best_sortino:
                best_sortino = current_sortino
                best_weights = weights.data.clone()
            
            if step % 200 == 0:
                logger.debug(f"  Step {step}: Sortino = {current_sortino:.4f}")
        
        logger.info(f"✅ 权重优化完成: 最佳 Sortino = {best_sortino:.4f}")
        logger.info(f"   最优权重: {best_weights.cpu().numpy().round(3)}")
        
        return best_weights, best_sortino
    
    def _compute_sortino_differentiable(
        self,
        signal: torch.Tensor,
        target_ret: torch.Tensor
    ) -> torch.Tensor:
        """
        可微分的 Sortino 计算
        
        注意：为了可微分，对仓位使用 sigmoid 而非 sign
        """
        # 仓位：使用 sigmoid 使其可微
        position = torch.sigmoid(signal * 5)  # 放大系数增加区分度
        
        # A股规则：只做多 (position ∈ [0, 1])
        
        # 换手率
        prev_pos = torch.roll(position, 1)
        prev_pos[0] = 0.0
        turnover = torch.abs(position - prev_pos)
        
        # 日收益
        pnl = position * target_ret - turnover * self.cost_rate
        
        # Sortino 计算
        mean_ret = pnl.mean()
        downside = pnl[pnl < 0]
        
        if len(downside) > 5:
            downside_std = downside.std() + 1e-6
        else:
            downside_std = pnl.std() + 1e-6
        
        sortino = mean_ret / downside_std * 15.87  # 年化
        
        return sortino
    
    def evaluate_combination(
        self,
        factor_matrix: torch.Tensor,
        weights: torch.Tensor,
        target_ret: torch.Tensor,
        test_start: int
    ) -> Tuple[torch.Tensor, float]:
        """
        在测试集上评估组合
        
        Returns:
            combined_signal: 组合信号
            test_sortino: 测试集 Sortino
        """
        test_factors = factor_matrix[test_start:]
        test_ret = target_ret[test_start:]
        
        # 处理 NaN
        test_factors = torch.nan_to_num(test_factors, nan=0.0)
        
        # 组合信号
        combined = (test_factors * weights).sum(dim=1)
        
        # 计算信号到仓位
        position = (torch.tanh(combined) > 0).float()
        
        # 日收益
        prev_pos = torch.roll(position, 1)
        prev_pos[0] = 0.0
        turnover = torch.abs(position - prev_pos)
        pnl = position * test_ret - turnover * self.cost_rate
        
        # Sortino
        mean_ret = pnl.mean()
        downside = pnl[pnl < 0]
        if len(downside) > 5:
            down_std = downside.std() + 1e-6
        else:
            down_std = pnl.std() + 1e-6
        
        sortino = (mean_ret / down_std * 15.87).item()
        
        # 返回完整长度的组合信号
        full_combined = (factor_matrix * weights).sum(dim=1)
        
        return full_combined, sortino
