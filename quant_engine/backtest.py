"""
回测引擎模块

评估因子的盈利能力
"""
import torch
import numpy as np
from typing import Tuple

from .config import config


class Backtest:
    """
    回测引擎
    
    基于信号评估策略表现，计算 Sortino 比率等指标
    """
    
    def __init__(self, cost_rate: float = None):
        """
        Args:
            cost_rate: 交易费率（双边）
        """
        self.cost_rate = cost_rate or config.COST_RATE
        
    def evaluate(
        self,
        factor: torch.Tensor,
        target_ret: torch.Tensor,
        train_split: int = None
    ) -> Tuple[torch.Tensor, float]:
        """
        评估单个因子的回测表现
        
        Args:
            factor: 因子值序列 [time_steps]
            target_ret: 目标收益率 [time_steps]
            train_split: 训练集截止位置
            
        Returns:
            sortino: Sortino 比率（作为奖励信号）
            total_return: 总收益率
        """
        if train_split is None:
            train_split = int(len(factor) * config.TRAIN_SPLIT_RATIO)
            
        # 使用训练集评估
        f = factor[:train_split]
        ret = target_ret[:train_split]
        
        # 检查有效性
        if torch.isnan(f).all() or (f == 0).all() or f.numel() < 10:
            return torch.tensor(-2.0, device=factor.device), 0.0
        
        # 信号 -> 仓位
        # Fill NaNs with 0 to safely handle rolling window padding
        f = torch.nan_to_num(f, nan=0.0)
        
        sig = torch.tanh(f)
        # A股规则: 只做多 (0/1)，禁止做空
        raw_pos = (sig > 0).float()
        
        # T+1 规则: 买入后次日才能卖出
        # 实现方式: 卖出信号延迟一天生效
        prev_pos = torch.roll(raw_pos, 1)
        prev_pos[0] = 0.0
        # 如果昨天持仓今天想卖，需要等到明天
        # 简化处理: 持仓状态保持至少一天
        pos = torch.where(
            (prev_pos > 0) & (raw_pos == 0),  # 昨天持仓今天想卖
            prev_pos,  # 保持持仓（T+1 延迟）
            raw_pos
        )
        
        # 换手率
        turnover = torch.abs(pos - torch.roll(pos, 1))
        turnover[0] = 0.0
        
        # 净收益（扣除交易成本）
        pnl = pos * ret - turnover * self.cost_rate
        
        # 计算 Sortino 比率
        mu = pnl.mean()
        std = pnl.std() + 1e-6
        
        # 下行风险
        downside_returns = pnl[pnl < 0]
        if downside_returns.numel() > 5:
            down_std = downside_returns.std() + 1e-6
            sortino = mu / down_std * 15.87  # 年化
        else:
            sortino = mu / std * 15.87
        
        # 惩罚项
        if mu < 0:
            sortino = torch.tensor(-2.0, device=factor.device)
        if turnover.mean() > 0.5:
            sortino = sortino - 1.0  # 惩罚过度交易
        if (pos == 0).all():
            sortino = torch.tensor(-2.0, device=factor.device)  # 惩罚不持仓
        
        sortino = torch.clamp(sortino, -3, 5)
        
        # 计算总收益
        equity = (1 + pnl).cumprod(dim=0)
        total_return = (equity[-1] - 1).item() if len(equity) > 0 else 0.0
        
        return sortino, total_return
    
    def full_report(
        self,
        factor: torch.Tensor,
        target_ret: torch.Tensor,
        dates: np.ndarray = None,
        train_split: int = None
    ) -> dict:
        """
        生成完整回测报告
        
        Args:
            factor: 因子值序列
            target_ret: 目标收益率
            dates: 日期序列
            train_split: 训练集截止位置
            
        Returns:
            包含各项指标的字典
        """
        if train_split is None:
            train_split = int(len(factor) * config.TRAIN_SPLIT_RATIO)
        
        # 测试集
        f_test = factor[train_split:]
        ret_test = target_ret[train_split:]
        
        if len(f_test) < 10:
            return {'error': '测试集数据不足'}
        
        # 信号 -> 仓位 (A股规则: 只做多)
        f_test = torch.nan_to_num(f_test, nan=0.0)
        sig = torch.tanh(f_test)
        raw_pos = (sig > 0).float()
        
        # T+1 规则
        prev_pos = torch.roll(raw_pos, 1)
        prev_pos[0] = 0.0
        pos = torch.where(
            (prev_pos > 0) & (raw_pos == 0),
            prev_pos,
            raw_pos
        )
        
        # 换手率
        turnover = torch.abs(pos - torch.roll(pos, 1))
        turnover[0] = 0.0
        
        # 日收益
        daily_ret = pos * ret_test - turnover * self.cost_rate
        daily_ret_np = daily_ret.cpu().numpy()
        
        # 净值曲线
        equity = (1 + daily_ret).cumprod(dim=0).cpu().numpy()
        
        # 计算指标
        total_ret = equity[-1] - 1
        ann_ret = equity[-1] ** (252 / len(equity)) - 1
        vol = np.std(daily_ret_np) * np.sqrt(252)
        sharpe = (ann_ret - 0.02) / (vol + 1e-6)
        
        # 最大回撤
        dd = 1 - equity / np.maximum.accumulate(equity)
        max_dd = np.max(dd)
        calmar = ann_ret / (max_dd + 1e-6)
        
        # 胜率
        win_rate = (daily_ret_np > 0).sum() / len(daily_ret_np)
        
        return {
            'test_period': f'{len(f_test)} days',
            'total_return': f'{total_ret:.2%}',
            'annual_return': f'{ann_ret:.2%}',
            'volatility': f'{vol:.2%}',
            'sharpe_ratio': f'{sharpe:.2f}',
            'max_drawdown': f'{max_dd:.2%}',
            'calmar_ratio': f'{calmar:.2f}',
            'win_rate': f'{win_rate:.2%}',
            'avg_turnover': f'{turnover.mean().item():.2%}',
            'equity_curve': equity,
        }
