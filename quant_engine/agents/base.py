"""
Agent 基类和信号定义
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
from enum import Enum


class SignalType(Enum):
    """信号类型"""
    BULLISH = "bullish"      # 看涨
    BEARISH = "bearish"      # 看跌
    NEUTRAL = "neutral"      # 中性


@dataclass
class Signal:
    """
    标准化的 Agent 信号输出
    """
    agent_name: str                          # Agent 名称
    signal_type: SignalType                  # 信号类型
    confidence: float                        # 置信度 0-1
    score: float = 0.0                       # 量化分数 -1 到 1
    reasoning: str = ""                      # 推理说明
    metadata: Dict[str, Any] = field(default_factory=dict)  # 额外数据
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "agent": self.agent_name,
            "signal": self.signal_type.value,
            "confidence": self.confidence,
            "score": self.score,
            "reasoning": self.reasoning,
            "metadata": self.metadata
        }


class BaseAgent(ABC):
    """
    Agent 基类
    
    所有分析 Agent 都继承此类
    """
    
    def __init__(self, name: str):
        self.name = name
        
    @abstractmethod
    async def analyze(self, ticker: str, data: Dict[str, Any]) -> Signal:
        """
        执行分析并返回信号
        
        Args:
            ticker: 股票代码
            data: 输入数据（行情、财务等）
            
        Returns:
            Signal: 标准化信号
        """
        pass
    
    def _create_signal(
        self,
        signal_type: SignalType,
        confidence: float,
        score: float = 0.0,
        reasoning: str = "",
        metadata: Dict = None
    ) -> Signal:
        """便捷方法创建信号"""
        return Signal(
            agent_name=self.name,
            signal_type=signal_type,
            confidence=min(max(confidence, 0), 1),  # 限制在 0-1
            score=min(max(score, -1), 1),           # 限制在 -1 到 1
            reasoning=reasoning,
            metadata=metadata or {}
        )
