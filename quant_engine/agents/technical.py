"""
Technical Agent

技术分析信号生成
"""
import numpy as np
import pandas as pd
from typing import Dict, Any
from loguru import logger

from .base import BaseAgent, Signal, SignalType


class TechnicalAgent(BaseAgent):
    """
    技术分析 Agent
    
    计算多种技术指标并生成综合信号
    """
    
    def __init__(self):
        super().__init__("Technical")
        
    async def analyze(self, ticker: str, data: Dict[str, Any]) -> Signal:
        """
        执行技术分析
        
        Args:
            ticker: 股票代码
            data: 包含 'prices' DataFrame
            
        Returns:
            技术分析信号
        """
        try:
            prices_df = data.get('prices')
            if prices_df is None or prices_df.empty:
                return self._create_signal(
                    signal_type=SignalType.NEUTRAL,
                    confidence=0.0,
                    reasoning="无价格数据"
                )
            
            # 计算各类技术指标
            trend_signal = self._calculate_trend(prices_df)
            momentum_signal = self._calculate_momentum(prices_df)
            volatility_signal = self._calculate_volatility(prices_df)
            
            # 加权综合
            weights = {'trend': 0.4, 'momentum': 0.35, 'volatility': 0.25}
            combined_score = (
                weights['trend'] * trend_signal['score'] +
                weights['momentum'] * momentum_signal['score'] +
                weights['volatility'] * volatility_signal['score']
            )
            
            # 判断信号类型
            if combined_score > 0.2:
                signal_type = SignalType.BULLISH
            elif combined_score < -0.2:
                signal_type = SignalType.BEARISH
            else:
                signal_type = SignalType.NEUTRAL
            
            confidence = min(abs(combined_score), 0.9)
            
            return self._create_signal(
                signal_type=signal_type,
                confidence=confidence,
                score=combined_score,
                reasoning=f"趋势:{trend_signal['score']:.2f}, 动量:{momentum_signal['score']:.2f}, 波动:{volatility_signal['score']:.2f}",
                metadata={
                    'trend': trend_signal,
                    'momentum': momentum_signal,
                    'volatility': volatility_signal
                }
            )
            
        except Exception as e:
            logger.error(f"[{self.name}] 分析失败: {e}")
            return self._create_signal(
                signal_type=SignalType.NEUTRAL,
                confidence=0.0,
                reasoning=f"分析失败: {str(e)}"
            )
    
    def _calculate_trend(self, df: pd.DataFrame) -> Dict[str, Any]:
        """计算趋势信号"""
        close = df['close'].values
        
        # 移动平均线
        ma20 = pd.Series(close).rolling(20).mean().iloc[-1]
        ma60 = pd.Series(close).rolling(60).mean().iloc[-1]
        current_price = close[-1]
        
        # 趋势判断
        score = 0.0
        if current_price > ma20 > ma60:
            score = 0.8  # 强势上涨
        elif current_price > ma20:
            score = 0.4  # 弱势上涨
        elif current_price < ma20 < ma60:
            score = -0.8  # 强势下跌
        elif current_price < ma20:
            score = -0.4  # 弱势下跌
            
        return {
            'score': score,
            'ma20': ma20,
            'ma60': ma60,
            'price': current_price
        }
    
    def _calculate_momentum(self, df: pd.DataFrame) -> Dict[str, Any]:
        """计算动量信号"""
        close = pd.Series(df['close'].values)
        
        # RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / (loss + 1e-6)
        rsi = 100 - (100 / (1 + rs))
        current_rsi = rsi.iloc[-1]
        
        # 动量得分
        if current_rsi > 70:
            score = -0.3  # 超买
        elif current_rsi < 30:
            score = 0.3   # 超卖
        elif current_rsi > 50:
            score = (current_rsi - 50) / 50  # 正动量
        else:
            score = (current_rsi - 50) / 50  # 负动量
            
        # MACD
        ema12 = close.ewm(span=12).mean()
        ema26 = close.ewm(span=26).mean()
        macd = ema12 - ema26
        signal_line = macd.ewm(span=9).mean()
        
        macd_signal = 0.3 if macd.iloc[-1] > signal_line.iloc[-1] else -0.3
        
        return {
            'score': (score + macd_signal) / 2,
            'rsi': current_rsi,
            'macd': macd.iloc[-1],
            'macd_signal': signal_line.iloc[-1]
        }
    
    def _calculate_volatility(self, df: pd.DataFrame) -> Dict[str, Any]:
        """计算波动率信号"""
        close = pd.Series(df['close'].values)
        high = pd.Series(df['high'].values)
        low = pd.Series(df['low'].values)
        
        # 历史波动率
        returns = close.pct_change()
        volatility = returns.rolling(20).std().iloc[-1] * np.sqrt(252)
        
        # ATR
        tr = pd.concat([
            high - low,
            abs(high - close.shift(1)),
            abs(low - close.shift(1))
        ], axis=1).max(axis=1)
        atr = tr.rolling(14).mean().iloc[-1]
        atr_ratio = atr / close.iloc[-1]
        
        # 波动率得分（高波动 = 风险高 = 负分）
        if volatility > 0.4:
            score = -0.5  # 高波动
        elif volatility > 0.25:
            score = 0.0   # 正常波动
        else:
            score = 0.3   # 低波动（相对安全）
            
        return {
            'score': score,
            'volatility': volatility,
            'atr': atr,
            'atr_ratio': atr_ratio
        }
