"""
Portfolio Agent

使用 LLM 进行最终投资决策
"""
from typing import Dict, Any, List
from loguru import logger

from .base import BaseAgent, Signal, SignalType
from .llm_client import llm_client


PORTFOLIO_SYSTEM_PROMPT = """你是一个专业的A股投资组合经理。根据提供的多维度分析信号，给出最终的投资建议。

分析原则：
1. 综合考虑因子挖掘、技术分析、风险评估的信号
2. 当信号方向一致时，增加置信度
3. 当信号冲突时，倾向于保守
4. 始终考虑风险管理建议

请以 JSON 格式返回分析结果，包含以下字段：
{
    "decision": "buy" | "sell" | "hold",
    "confidence": 0.0-1.0,
    "position_size": 0.0-1.0,
    "reasoning": "详细分析理由",
    "risk_warning": "主要风险提示"
}"""


class PortfolioAgent(BaseAgent):
    """
    组合管理 Agent
    
    使用 DeepSeek LLM 综合所有信号做出最终决策
    """
    
    def __init__(self):
        super().__init__("Portfolio")
        
    async def analyze(self, ticker: str, data: Dict[str, Any]) -> Signal:
        """
        综合分析并做出决策
        
        Args:
            ticker: 股票代码
            data: 包含 'signals' (其他 Agent 信号列表)
            
        Returns:
            最终投资决策信号
        """
        try:
            signals: List[Signal] = data.get('signals', [])
            
            if not signals:
                return self._create_signal(
                    signal_type=SignalType.NEUTRAL,
                    confidence=0.0,
                    reasoning="无输入信号"
                )
            
            # 构建 LLM 输入
            user_content = self._build_prompt(ticker, signals)
            
            # 调用 LLM
            result = await llm_client.analyze_with_prompt(
                system_prompt=PORTFOLIO_SYSTEM_PROMPT,
                user_content=user_content,
                json_mode=True
            )
            
            if result and 'decision' in result:
                return self._parse_llm_response(result)
            else:
                # LLM 失败时使用规则回退
                return self._fallback_decision(signals)
                
        except Exception as e:
            logger.error(f"[{self.name}] 分析失败: {e}")
            return self._fallback_decision(data.get('signals', []))
    
    def _build_prompt(self, ticker: str, signals: List[Signal]) -> str:
        """构建 LLM 输入"""
        lines = [f"## 股票: {ticker}\n"]
        lines.append("## 各 Agent 分析结果:\n")
        
        for sig in signals:
            lines.append(f"### {sig.agent_name}")
            lines.append(f"- 信号: {sig.signal_type.value}")
            lines.append(f"- 置信度: {sig.confidence:.2f}")
            lines.append(f"- 量化分数: {sig.score:.2f}")
            lines.append(f"- 分析: {sig.reasoning}")
            if sig.metadata:
                for k, v in sig.metadata.items():
                    if not isinstance(v, dict):
                        lines.append(f"- {k}: {v}")
            lines.append("")
        
        return "\n".join(lines)
    
    def _parse_llm_response(self, result: Dict) -> Signal:
        """解析 LLM 响应"""
        decision = result.get('decision', 'hold')
        confidence = float(result.get('confidence', 0.5))
        position_size = float(result.get('position_size', 0.0))
        reasoning = result.get('reasoning', '')
        risk_warning = result.get('risk_warning', '')
        
        if decision == 'buy':
            signal_type = SignalType.BULLISH
            score = confidence
        elif decision == 'sell':
            signal_type = SignalType.BEARISH
            score = -confidence
        else:
            signal_type = SignalType.NEUTRAL
            score = 0.0
        
        return self._create_signal(
            signal_type=signal_type,
            confidence=confidence,
            score=score,
            reasoning=f"{reasoning}\n⚠️ {risk_warning}",
            metadata={
                'decision': decision,
                'position_size': position_size,
                'llm_response': result
            }
        )
    
    def _fallback_decision(self, signals: List[Signal]) -> Signal:
        """LLM 失败时的规则回退"""
        if not signals:
            return self._create_signal(
                signal_type=SignalType.NEUTRAL,
                confidence=0.0,
                reasoning="无信号输入"
            )
        
        # 简单投票
        bullish = sum(1 for s in signals if s.signal_type == SignalType.BULLISH)
        bearish = sum(1 for s in signals if s.signal_type == SignalType.BEARISH)
        
        avg_score = sum(s.score for s in signals) / len(signals)
        avg_confidence = sum(s.confidence for s in signals) / len(signals)
        
        if bullish > bearish and avg_score > 0.2:
            signal_type = SignalType.BULLISH
        elif bearish > bullish and avg_score < -0.2:
            signal_type = SignalType.BEARISH
        else:
            signal_type = SignalType.NEUTRAL
        
        return self._create_signal(
            signal_type=signal_type,
            confidence=avg_confidence,
            score=avg_score,
            reasoning=f"规则投票: 看涨{bullish}票, 看跌{bearish}票",
            metadata={'fallback': True}
        )
