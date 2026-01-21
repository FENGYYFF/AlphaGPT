"""
仓位管理模块

根据信号强度和资金情况计算实际持仓
"""
import numpy as np
from typing import Tuple
from dataclasses import dataclass
from loguru import logger


@dataclass
class Trade:
    """交易记录"""
    date: str
    action: str  # 'BUY' or 'SELL'
    price: float
    shares: int
    amount: float
    position_after: int
    cash_after: float


class PositionManager:
    """
    仓位管理器
    
    功能：
    1. 根据信号强度计算目标仓位
    2. 考虑资金限制和手数约束
    3. 模拟真实交易并记录
    """
    
    def __init__(
        self,
        initial_capital: float = 100000,
        lot_size: int = 100,
        cost_rate: float = 0.0005
    ):
        """
        Args:
            initial_capital: 初始资金（元）
            lot_size: 每手股数
            cost_rate: 交易费率
        """
        self.initial_capital = initial_capital
        self.lot_size = lot_size
        self.cost_rate = cost_rate
        
        # 状态
        self.cash = initial_capital
        self.position = 0  # 持仓股数
        self.trades = []
        
    def reset(self):
        """重置状态"""
        self.cash = self.initial_capital
        self.position = 0
        self.trades = []
    
    def calculate_target_shares(self, signal: float, price: float) -> int:
        """
        根据信号强度计算目标持仓股数
        
        Args:
            signal: 组合信号值
            price: 当前股价
            
        Returns:
            target_shares: 目标持仓股数（手的倍数）
        """
        # 信号映射到仓位比例 [0, 1]
        # tanh(signal) ∈ [-1, 1] -> 仓位比例 ∈ [0, 1]
        position_ratio = (np.tanh(signal) + 1) / 2
        
        # 仓位比例阈值：低于 0.3 不持仓，高于 0.7 满仓
        if position_ratio < 0.3:
            position_ratio = 0.0
        elif position_ratio > 0.7:
            position_ratio = 1.0
        else:
            # 线性映射 [0.3, 0.7] -> [0, 1]
            position_ratio = (position_ratio - 0.3) / 0.4
        
        # 可用总资金
        total_value = self.cash + self.position * price
        
        # 最大可买股数
        max_shares = int(total_value / price / self.lot_size) * self.lot_size
        
        # 目标股数
        target_shares = int(max_shares * position_ratio / self.lot_size) * self.lot_size
        
        return target_shares
    
    def execute_day(
        self,
        date: str,
        signal: float,
        price: float,
        apply_t1: bool = True,
        prev_signal: float = None
    ) -> Tuple[int, float]:
        """
        执行一天的交易
        
        Args:
            date: 日期
            signal: 今日信号
            price: 今日收盘价
            apply_t1: 是否应用 T+1 规则
            prev_signal: 昨日信号（用于 T+1 判断）
            
        Returns:
            position: 交易后持仓
            cash: 交易后现金
        """
        target_shares = self.calculate_target_shares(signal, price)
        current_shares = self.position
        
        # T+1 规则：如果昨天买入（prev_signal > 0 且当前有仓位），今天不能卖
        if apply_t1 and prev_signal is not None:
            if prev_signal > 0 and current_shares > 0 and target_shares < current_shares:
                # 昨天是买入信号且有仓位，今天不能卖
                target_shares = current_shares
        
        delta = target_shares - current_shares
        
        if delta > 0:
            # 买入
            buy_shares = delta
            buy_amount = buy_shares * price
            cost = buy_amount * self.cost_rate
            total_cost = buy_amount + cost
            
            if total_cost <= self.cash:
                self.cash -= total_cost
                self.position += buy_shares
                
                self.trades.append(Trade(
                    date=date,
                    action='BUY',
                    price=price,
                    shares=buy_shares,
                    amount=buy_amount,
                    position_after=self.position,
                    cash_after=self.cash
                ))
        
        elif delta < 0:
            # 卖出
            sell_shares = -delta
            sell_amount = sell_shares * price
            cost = sell_amount * self.cost_rate
            net_receive = sell_amount - cost
            
            self.cash += net_receive
            self.position -= sell_shares
            
            self.trades.append(Trade(
                date=date,
                action='SELL',
                price=price,
                shares=sell_shares,
                amount=sell_amount,
                position_after=self.position,
                cash_after=self.cash
            ))
        
        return self.position, self.cash
    
    def get_total_value(self, current_price: float) -> float:
        """获取账户总价值"""
        return self.cash + self.position * current_price
    
    def get_trades_summary(self) -> dict:
        """获取交易统计"""
        if not self.trades:
            return {'total_trades': 0}
        
        buy_trades = [t for t in self.trades if t.action == 'BUY']
        sell_trades = [t for t in self.trades if t.action == 'SELL']
        
        return {
            'total_trades': len(self.trades),
            'buy_count': len(buy_trades),
            'sell_count': len(sell_trades),
            'total_buy_amount': sum(t.amount for t in buy_trades),
            'total_sell_amount': sum(t.amount for t in sell_trades),
        }
