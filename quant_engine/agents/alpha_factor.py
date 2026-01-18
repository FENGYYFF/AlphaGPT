"""
AlphaFactor Agent

封装因子挖掘引擎，生成量化信号
"""
import torch
from typing import Dict, Any, Optional
from loguru import logger

from .base import BaseAgent, Signal, SignalType
from ..miner import DeepQuantMiner
from ..config import config


class AlphaFactorAgent(BaseAgent):
    """
    因子挖掘 Agent
    
    使用 AlphaGPT Transformer 模型生成因子信号
    """
    
    def __init__(self, use_pretrained: bool = True):
        """
        Args:
            use_pretrained: 是否使用预训练模型（如有）
        """
        super().__init__("AlphaFactor")
        self.miner: Optional[DeepQuantMiner] = None
        self.use_pretrained = use_pretrained
        
    async def analyze(self, ticker: str, data: Dict[str, Any]) -> Signal:
        """
        执行因子分析
        
        Args:
            ticker: 股票代码
            data: 包含 'iterations' 等配置
            
        Returns:
            因子信号
        """
        iterations = data.get('iterations', 50)
        
        try:
            # 初始化挖掘器
            self.miner = DeepQuantMiner(ticker=ticker, use_mongo=True)
            
            # 训练因子
            logger.info(f"[{self.name}] 开始因子挖掘: {ticker}")
            self.miner.train(iterations=iterations, show_progress=True)
            
            # 获取结果
            best_sortino = self.miner.best_sortino
            best_formula = self.miner.decode_formula()
            
            # 评估样本外
            oos_report = self.miner.evaluate_oos()
            
            # 生成信号
            if best_sortino > 1.0:
                signal_type = SignalType.BULLISH
                confidence = min(best_sortino / 3.0, 0.9)
            elif best_sortino < -0.5:
                signal_type = SignalType.BEARISH
                confidence = min(abs(best_sortino) / 3.0, 0.9)
            else:
                signal_type = SignalType.NEUTRAL
                confidence = 0.5
            
            # 量化分数 [-1, 1]
            score = max(-1, min(1, best_sortino / 3.0))
            
            return self._create_signal(
                signal_type=signal_type,
                confidence=confidence,
                score=score,
                reasoning=f"因子公式: {best_formula}, Sortino: {best_sortino:.2f}",
                metadata={
                    "formula": best_formula,
                    "sortino": best_sortino,
                    "oos_report": oos_report
                }
            )
            
        except Exception as e:
            logger.error(f"[{self.name}] 分析失败: {e}")
            return self._create_signal(
                signal_type=SignalType.NEUTRAL,
                confidence=0.0,
                score=0.0,
                reasoning=f"分析失败: {str(e)}"
            )
        finally:
            if self.miner:
                self.miner.close()
    
    def get_latest_factor_value(self) -> Optional[float]:
        """获取最新因子值（用于实时交易）"""
        if self.miner and self.miner.best_formula_tokens:
            factor = self.miner.execute_formula(self.miner.best_formula_tokens)
            if factor is not None:
                return factor[-1].item()
        return None
