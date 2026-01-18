"""
Risk Agent

风险评估和仓位管理
"""
from typing import Dict, Any, List
from loguru import logger

from .base import BaseAgent, Signal, SignalType


class RiskAgent(BaseAgent):
    """
    风险管理 Agent
    
    评估综合风险并给出仓位建议
    """
    
    def __init__(self, max_position: float = 0.3):
        """
        Args:
            max_position: 单只股票最大仓位比例
        """
        super().__init__("Risk")
        self.max_position = max_position
        
    async def analyze(self, ticker: str, data: Dict[str, Any]) -> Signal:
        """
        执行风险评估
        
        Args:
            ticker: 股票代码
            data: 包含其他 Agent 的信号列表 'signals'
            
        Returns:
            风险评估信号和仓位建议
        """
        try:
            signals: List[Signal] = data.get('signals', [])
            prices_df = data.get('prices')
            
            # 1. 信号一致性评估
            consistency_score = self._evaluate_consistency(signals)
            
            # 2. 波动率风险
            volatility_risk = self._evaluate_volatility_risk(prices_df)
            
            # 3. 综合风险评分
            risk_score = (consistency_score * 0.5 + (1 - volatility_risk) * 0.5)
            
            # 4. 计算建议仓位
            avg_signal_score = sum(s.score for s in signals) / len(signals) if signals else 0
            
            if avg_signal_score > 0.3 and risk_score > 0.5:
                position_pct = min(self.max_position, risk_score * self.max_position)
                signal_type = SignalType.BULLISH
            elif avg_signal_score < -0.3:
                position_pct = 0.0  # 不建议做多
                signal_type = SignalType.BEARISH
            else:
                position_pct = self.max_position * 0.3  # 小仓位
                signal_type = SignalType.NEUTRAL
            
            # 5. 止损位
            if prices_df is not None and not prices_df.empty:
                current_price = prices_df['close'].iloc[-1]
                atr = self._calculate_atr(prices_df)
                stop_loss = current_price - 2 * atr
                take_profit = current_price + 3 * atr
            else:
                stop_loss = 0
                take_profit = 0
                current_price = 0
            
            return self._create_signal(
                signal_type=signal_type,
                confidence=risk_score,
                score=avg_signal_score * risk_score,
                reasoning=f"一致性:{consistency_score:.2f}, 波动风险:{volatility_risk:.2f}, 建议仓位:{position_pct:.1%}",
                metadata={
                    'position_pct': position_pct,
                    'stop_loss': stop_loss,
                    'take_profit': take_profit,
                    'current_price': current_price,
                    'risk_score': risk_score
                }
            )
            
        except Exception as e:
            logger.error(f"[{self.name}] 分析失败: {e}")
            return self._create_signal(
                signal_type=SignalType.NEUTRAL,
                confidence=0.0,
                reasoning=f"分析失败: {str(e)}",
                metadata={'position_pct': 0.0}
            )
    
    def _evaluate_consistency(self, signals: List[Signal]) -> float:
        """评估信号一致性"""
        if not signals:
            return 0.5
            
        bullish_count = sum(1 for s in signals if s.signal_type == SignalType.BULLISH)
        bearish_count = sum(1 for s in signals if s.signal_type == SignalType.BEARISH)
        
        total = len(signals)
        consistency = max(bullish_count, bearish_count) / total
        
        return consistency
    
    def _evaluate_volatility_risk(self, prices_df) -> float:
        """评估波动率风险 (0=低风险, 1=高风险)"""
        if prices_df is None or prices_df.empty:
            return 0.5
            
        import pandas as pd
        close = pd.Series(prices_df['close'].values)
        returns = close.pct_change().dropna()
        
        volatility = returns.std() * (252 ** 0.5)  # 年化波动率
        
        # 归一化到 0-1
        if volatility > 0.5:
            return 1.0
        elif volatility < 0.15:
            return 0.2
        else:
            return (volatility - 0.15) / 0.35
    
    def _calculate_atr(self, prices_df, period: int = 14) -> float:
        """计算 ATR"""
        import pandas as pd
        high = pd.Series(prices_df['high'].values)
        low = pd.Series(prices_df['low'].values)
        close = pd.Series(prices_df['close'].values)
        
        tr = pd.concat([
            high - low,
            abs(high - close.shift(1)),
            abs(low - close.shift(1))
        ], axis=1).max(axis=1)
        
        return tr.rolling(period).mean().iloc[-1]
