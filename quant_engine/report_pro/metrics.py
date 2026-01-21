"""
扩展指标计算模块

计算专业级量化分析所需的各类风险收益指标
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
from dataclasses import dataclass
from loguru import logger


@dataclass
class ExtendedMetricsResult:
    """扩展指标结果"""
    # 收益指标
    total_return: float           # 累计收益率
    annual_return: float          # 年化收益率
    benchmark_return: float       # 基准收益率
    excess_return: float          # 超额收益 (Alpha)
    beta: float                   # Beta 系数
    
    # 风险调整收益
    sharpe_ratio: float           # 夏普比率
    sortino_ratio: float          # 索提诺比率
    calmar_ratio: float           # 卡玛比率
    information_ratio: float      # 信息比率
    
    # 风险指标
    volatility: float             # 年化波动率
    downside_volatility: float    # 下行波动率
    max_drawdown: float           # 最大回撤
    max_drawdown_duration: int    # 最大回撤持续天数
    recovery_days: int            # 回撤恢复天数
    var_95: float                 # 95% VaR
    cvar_95: float                # 95% CVaR (ES)
    
    # 交易统计
    total_trades: int             # 总交易次数
    win_rate: float               # 胜率
    profit_factor: float          # 盈亏比
    avg_win: float                # 平均盈利
    avg_loss: float               # 平均亏损
    max_win: float                # 最大单笔盈利
    max_loss: float               # 最大单笔亏损
    avg_holding_days: float       # 平均持仓天数
    max_holding_days: int         # 最长持仓天数
    max_consecutive_wins: int     # 最大连续盈利
    max_consecutive_losses: int   # 最大连续亏损


class ExtendedMetrics:
    """扩展指标计算器"""
    
    def __init__(self, risk_free_rate: float = 0.02):
        """
        Args:
            risk_free_rate: 无风险利率 (年化)
        """
        self.rf = risk_free_rate
        self.daily_rf = risk_free_rate / 252
    
    def calculate_all(
        self,
        daily_returns: np.ndarray,
        benchmark_returns: Optional[np.ndarray],
        trades: list,
        equity_curve: np.ndarray
    ) -> ExtendedMetricsResult:
        """
        计算所有扩展指标
        
        Args:
            daily_returns: 策略日收益率序列
            benchmark_returns: 基准日收益率序列 (可选)
            trades: 交易记录列表
            equity_curve: 净值曲线
            
        Returns:
            ExtendedMetricsResult 数据类
        """
        n_days = len(daily_returns)
        
        # === 收益指标 ===
        total_return = (equity_curve[-1] - 1) * 100 if len(equity_curve) > 0 else 0
        annual_return = self._annualize_return(total_return / 100, n_days) * 100
        
        # 基准收益
        if benchmark_returns is not None and len(benchmark_returns) > 0:
            benchmark_equity = np.cumprod(1 + benchmark_returns)
            benchmark_return = (benchmark_equity[-1] - 1) * 100
        else:
            benchmark_return = 0.0
        
        excess_return = total_return - benchmark_return
        
        # Beta (相对于基准的系统性风险)
        beta = self._calculate_beta(daily_returns, benchmark_returns)
        
        # === 风险指标 ===
        volatility = np.std(daily_returns) * np.sqrt(252) * 100
        downside_vol = self._calculate_downside_volatility(daily_returns) * 100
        
        # 回撤分析
        max_dd, dd_duration, recovery = self._analyze_drawdown(equity_curve)
        
        # VaR 和 CVaR
        var_95, cvar_95 = self._calculate_var_cvar(daily_returns)
        
        # === 风险调整收益 ===
        sharpe = self._calculate_sharpe(daily_returns)
        sortino = self._calculate_sortino(daily_returns)
        calmar = annual_return / max(max_dd, 0.01)  # 避免除零
        ir = self._calculate_information_ratio(daily_returns, benchmark_returns)
        
        # === 交易统计 ===
        trade_stats = self._analyze_trades(trades)
        
        return ExtendedMetricsResult(
            # 收益
            total_return=total_return,
            annual_return=annual_return,
            benchmark_return=benchmark_return,
            excess_return=excess_return,
            beta=beta,
            # 风险调整
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            calmar_ratio=calmar,
            information_ratio=ir,
            # 风险
            volatility=volatility,
            downside_volatility=downside_vol,
            max_drawdown=max_dd,
            max_drawdown_duration=dd_duration,
            recovery_days=recovery,
            var_95=var_95,
            cvar_95=cvar_95,
            # 交易
            **trade_stats
        )
    
    def _annualize_return(self, total_return: float, n_days: int) -> float:
        """年化收益率"""
        if n_days <= 0:
            return 0.0
        return (1 + total_return) ** (252 / n_days) - 1
    
    def _calculate_beta(
        self, 
        returns: np.ndarray, 
        benchmark: Optional[np.ndarray]
    ) -> float:
        """计算 Beta 系数"""
        if benchmark is None or len(benchmark) == 0:
            return 1.0
        
        min_len = min(len(returns), len(benchmark))
        r = returns[:min_len]
        b = benchmark[:min_len]
        
        cov = np.cov(r, b)[0, 1]
        var_b = np.var(b)
        
        return cov / var_b if var_b > 1e-10 else 1.0
    
    def _calculate_downside_volatility(self, returns: np.ndarray) -> float:
        """下行波动率 (只考虑负收益)"""
        negative_returns = returns[returns < 0]
        if len(negative_returns) == 0:
            return 0.0
        return np.std(negative_returns) * np.sqrt(252)
    
    def _analyze_drawdown(self, equity: np.ndarray) -> Tuple[float, int, int]:
        """
        回撤分析
        
        Returns:
            (最大回撤%, 最大回撤持续天数, 恢复天数)
        """
        if len(equity) == 0:
            return 0.0, 0, 0
        
        # 计算回撤序列
        running_max = np.maximum.accumulate(equity)
        drawdown = (running_max - equity) / running_max * 100
        
        max_dd = np.max(drawdown)
        
        # 找最大回撤的起止点
        max_dd_idx = np.argmax(drawdown)
        peak_idx = np.argmax(equity[:max_dd_idx + 1]) if max_dd_idx > 0 else 0
        
        dd_duration = max_dd_idx - peak_idx
        
        # 恢复天数 (从最低点到恢复新高)
        recovery = 0
        if max_dd_idx < len(equity) - 1:
            for i in range(max_dd_idx + 1, len(equity)):
                if equity[i] >= running_max[max_dd_idx]:
                    recovery = i - max_dd_idx
                    break
            else:
                recovery = len(equity) - max_dd_idx  # 尚未恢复
        
        return max_dd, dd_duration, recovery
    
    def _calculate_var_cvar(
        self, 
        returns: np.ndarray, 
        confidence: float = 0.95
    ) -> Tuple[float, float]:
        """
        计算 VaR 和 CVaR (Expected Shortfall)
        
        Args:
            returns: 日收益率
            confidence: 置信水平
            
        Returns:
            (VaR%, CVaR%)
        """
        if len(returns) == 0:
            return 0.0, 0.0
        
        # VaR: 给定置信水平下的最大损失
        var = np.percentile(returns, (1 - confidence) * 100) * 100
        
        # CVaR: 超过 VaR 的平均损失
        threshold = np.percentile(returns, (1 - confidence) * 100)
        tail_returns = returns[returns <= threshold]
        cvar = np.mean(tail_returns) * 100 if len(tail_returns) > 0 else var
        
        return abs(var), abs(cvar)
    
    def _calculate_sharpe(self, returns: np.ndarray) -> float:
        """夏普比率"""
        if len(returns) == 0 or np.std(returns) < 1e-10:
            return 0.0
        excess = returns - self.daily_rf
        return np.mean(excess) / np.std(returns) * np.sqrt(252)
    
    def _calculate_sortino(self, returns: np.ndarray) -> float:
        """索提诺比率"""
        if len(returns) == 0:
            return 0.0
        
        excess = returns - self.daily_rf
        negative = returns[returns < 0]
        downside_std = np.std(negative) if len(negative) > 0 else 1e-10
        
        return np.mean(excess) / downside_std * np.sqrt(252)
    
    def _calculate_information_ratio(
        self, 
        returns: np.ndarray, 
        benchmark: Optional[np.ndarray]
    ) -> float:
        """信息比率"""
        if benchmark is None or len(benchmark) == 0:
            return 0.0
        
        min_len = min(len(returns), len(benchmark))
        active_returns = returns[:min_len] - benchmark[:min_len]
        
        tracking_error = np.std(active_returns) * np.sqrt(252)
        if tracking_error < 1e-10:
            return 0.0
        
        return np.mean(active_returns) * 252 / tracking_error
    
    def _analyze_trades(self, trades: list) -> Dict:
        """交易统计分析"""
        result = {
            'total_trades': 0,
            'win_rate': 0.0,
            'profit_factor': 0.0,
            'avg_win': 0.0,
            'avg_loss': 0.0,
            'max_win': 0.0,
            'max_loss': 0.0,
            'avg_holding_days': 0.0,
            'max_holding_days': 0,
            'max_consecutive_wins': 0,
            'max_consecutive_losses': 0
        }
        
        if not trades:
            return result
        
        # 过滤出平仓交易 (有收益记录的)
        closed_trades = [t for t in trades if t.get('pnl_pct', 0) != 0]
        
        if not closed_trades:
            return result
        
        pnls = [t['pnl_pct'] for t in closed_trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p < 0]
        
        result['total_trades'] = len(closed_trades)
        result['win_rate'] = len(wins) / len(closed_trades) * 100
        result['avg_win'] = np.mean(wins) if wins else 0.0
        result['avg_loss'] = np.mean(losses) if losses else 0.0
        result['max_win'] = max(pnls) if pnls else 0.0
        result['max_loss'] = min(pnls) if pnls else 0.0
        
        # 盈亏比
        if result['avg_loss'] != 0:
            result['profit_factor'] = abs(result['avg_win'] / result['avg_loss'])
        
        # 持仓天数分析
        holding_days = []
        for t in closed_trades:
            if t.get('entry_date') and t.get('date'):
                try:
                    entry = pd.to_datetime(str(t['entry_date']), format='%Y%m%d')
                    exit_date = pd.to_datetime(str(t['date']), format='%Y%m%d')
                    days = (exit_date - entry).days
                    holding_days.append(days)
                except:
                    pass
        
        if holding_days:
            result['avg_holding_days'] = np.mean(holding_days)
            result['max_holding_days'] = max(holding_days)
        
        # 连续盈亏
        result['max_consecutive_wins'] = self._max_consecutive(pnls, lambda x: x > 0)
        result['max_consecutive_losses'] = self._max_consecutive(pnls, lambda x: x < 0)
        
        return result
    
    def _max_consecutive(self, values: list, condition) -> int:
        """计算满足条件的最大连续次数"""
        max_count = 0
        current_count = 0
        
        for v in values:
            if condition(v):
                current_count += 1
                max_count = max(max_count, current_count)
            else:
                current_count = 0
        
        return max_count


def calculate_rolling_metrics(
    daily_returns: np.ndarray,
    window: int = 30
) -> Dict[str, np.ndarray]:
    """
    计算滚动指标
    
    Args:
        daily_returns: 日收益率序列
        window: 滚动窗口大小
        
    Returns:
        Dict 包含滚动夏普、滚动波动率等
    """
    n = len(daily_returns)
    
    rolling_sharpe = np.full(n, np.nan)
    rolling_volatility = np.full(n, np.nan)
    rolling_return = np.full(n, np.nan)
    
    rf_daily = 0.02 / 252
    
    for i in range(window - 1, n):
        window_ret = daily_returns[i - window + 1:i + 1]
        
        # 滚动夏普
        excess = window_ret - rf_daily
        if np.std(window_ret) > 1e-10:
            rolling_sharpe[i] = np.mean(excess) / np.std(window_ret) * np.sqrt(252)
        
        # 滚动波动率
        rolling_volatility[i] = np.std(window_ret) * np.sqrt(252) * 100
        
        # 滚动收益
        rolling_return[i] = np.prod(1 + window_ret) - 1
    
    return {
        'rolling_sharpe': rolling_sharpe,
        'rolling_volatility': rolling_volatility,
        'rolling_return': rolling_return
    }
