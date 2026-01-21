"""
FinLab-style Vectorized Backtest Engine
"""
import pandas as pd
import numpy as np
from typing import Optional, Union, Dict
from loguru import logger
from .report import ReportGenerator
from .config import config
from .data_loader import DataLoader

def sim(
    position: Union[pd.Series, pd.DataFrame],
    resample: str = None,
    fee_ratio: float = 1.425/1000,
    tax_ratio: float = 1/1000,
    name: str = "AlphaGPT Strategy",
    upload: bool = False  # Keep API compatible with FinLab
) -> 'BacktestResult':
    """
    向量化回测引擎
    
    Args:
        position: 持仓信号 (Boolean Series or Float Series)
        resample: 调仓频率 (e.g. 'M', 'W') - 暂未完全支持自动resample，保留接口
        fee_ratio: 手续费率
        tax_ratio: 印花税率
        name: 策略名称
        
    Returns:
        BacktestResult 对象，包含 metrics 和 plot 方法
    """
    logger.info(f"🚀 开始向量化回测: {name}")
    
    # 1. 对齐数据
    # position index 必须是 datetime
    if not isinstance(position.index, pd.DatetimeIndex):
        try:
            position.index = pd.to_datetime(position.index)
        except:
            raise ValueError("Position index must be convertible to DatetimeIndex")
            
    # 获取价格数据 (尝试从 DataLoader获取，假设 position 的 index 覆盖了所需范围)
    # 这里为了简单，我们重新加载一下数据，或者需要用户传入。
    # 为了保持 sim(position) 的简洁接口，我们尝试通过 ticker 推断或者全局 context
    # 暂时 trick: 假设 position 是单只股票，我们需要 context 里的 ticker
    # 更好的方式：position 如果是 DataFrame，列名即 ticker
    
    # 获取 ticker: 如果是 Series，暂时无法得知 ticker，需要 context。
    # 这里简化：假设是单只股票回测，使用 config.DEFAULT_TICKER 或最近使用的 ticker
    from .data import _loader
    ticker = _loader.ticker if _loader else config.DEFAULT_TICKER
    dl = DataLoader(ticker)
    prices_df = dl.load()
    prices_df['trade_date'] = pd.to_datetime(prices_df['trade_date'])
    prices = prices_df.set_index('trade_date').sort_index()
    
    # 对齐索引
    common_idx = position.index.intersection(prices.index)
    pos = position.loc[common_idx]
    prices = prices.loc[common_idx]
    
    # 2. 计算收益
    # 归一化仓位到 [0, 1]
    if pos.dtype == bool:
        pos = pos.astype(float)
    
    # 简单 T+1 模拟: 今天出信号，明天开盘买入/或者收盘买入
    # FinLab 默认是 Next Open 交易。A股通常也是。
    # 这里我们简化为 Close to Close 收益，信号延迟一天生效
    
    # 实际持仓 (Signal lagged by 1 day)
    holdings = pos.shift(1).fillna(0)
    
    # Close-to-Close Returns
    pct_change = prices['close'].pct_change().fillna(0)
    
    # Strategy Returns (before cost)
    strategy_ret = holdings * pct_change
    
    # Cost
    # Turnover: abs(holdings - prev_holdings)
    # Buy Cost: fee
    # Sell Cost: fee + tax
    prev_holdings = holdings.shift(1).fillna(0)
    diff = holdings - prev_holdings
    
    buy_turnover = diff.clip(lower=0)
    sell_turnover = -diff.clip(upper=0)
    
    cost = (buy_turnover * fee_ratio) + (sell_turnover * (fee_ratio + tax_ratio))
    
    # Net Returns
    net_ret = strategy_ret - (cost * prices['close'] / prices['close']) # approximate cost impact
    
    # Cumulative Return (Equity Curve)
    equity = (1 + net_ret).cumprod()
    
    # 3. 封装结果
    return BacktestResult(equity, net_ret, usage_stats={
        'ticker': ticker,
        'trades': (diff != 0).sum()
    })

class BacktestResult:
    def __init__(self, equity: pd.Series, ret: pd.Series, usage_stats: Dict):
        self.equity = equity
        self.ret = ret
        self.stats = usage_stats
        self.metrics = Metrics(equity, ret)
        
    def display(self):
        """Show basic stats"""
        print(f"CAGR: {self.metrics.cagr():.2%}")
        print(f"Sharpe: {self.metrics.sharpe_ratio():.2f}")
        print(f"Max Drawdown: {self.metrics.max_drawdown():.2%}")
        
    def get_stats(self):
        return {
            'cagr': self.metrics.cagr(),
            'monthly_sharpe': self.metrics.sharpe_ratio(),
            'max_drawdown': self.metrics.max_drawdown()
        }

class Metrics:
    def __init__(self, equity, ret):
        self.equity = equity
        self.ret = ret
        
    def cagr(self):
        if len(self.equity) < 1: return 0.0
        days = (self.equity.index[-1] - self.equity.index[0]).days
        if days == 0: return 0.0
        return (self.equity.iloc[-1] / self.equity.iloc[0]) ** (365/days) - 1
        
    def sharpe_ratio(self):
        return self.ret.mean() / (self.ret.std() + 1e-9) * np.sqrt(252)
        
    def max_drawdown(self):
        peak = self.equity.cummax()
        dd = (self.equity - peak) / peak
        return dd.min()

