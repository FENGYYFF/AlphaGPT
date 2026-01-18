"""
Agent 编排器

协调多个 Agent 执行分析流程
"""
import asyncio
from typing import Dict, Any, List, Optional
from loguru import logger
import pandas as pd

from .agents.base import Signal
from .agents.alpha_factor import AlphaFactorAgent
from .agents.technical import TechnicalAgent
from .agents.risk import RiskAgent
from .agents.portfolio import PortfolioAgent
from .data_loader import DataLoader


class AgentOrchestrator:
    """
    Agent 编排器
    
    协调多个分析 Agent 的执行流程
    """
    
    def __init__(
        self,
        enable_alpha: bool = True,
        enable_technical: bool = True,
        enable_llm: bool = True,
        factor_iterations: int = 50
    ):
        """
        Args:
            enable_alpha: 是否启用因子挖掘（耗时较长）
            enable_technical: 是否启用技术分析
            enable_llm: 是否启用 LLM 决策
            factor_iterations: 因子挖掘迭代次数
        """
        self.enable_alpha = enable_alpha
        self.enable_technical = enable_technical
        self.enable_llm = enable_llm
        self.factor_iterations = factor_iterations
        
        # 初始化 Agents
        self.alpha_agent = AlphaFactorAgent() if enable_alpha else None
        self.technical_agent = TechnicalAgent() if enable_technical else None
        self.risk_agent = RiskAgent()
        self.portfolio_agent = PortfolioAgent() if enable_llm else None
        
        # 数据加载器
        self.data_loader: Optional[DataLoader] = None
        
    async def analyze(self, ticker: str) -> Dict[str, Any]:
        """
        执行完整分析流程
        
        Args:
            ticker: 股票代码
            
        Returns:
            包含所有分析结果的字典
        """
        logger.info(f"🚀 开始多 Agent 分析: {ticker}")
        
        results = {
            'ticker': ticker,
            'signals': [],
            'final_decision': None,
            'errors': []
        }
        
        try:
            # 1. 加载数据
            logger.info("📊 加载行情数据...")
            self.data_loader = DataLoader(ticker=ticker)
            prices_df = self.data_loader.load()
            
            # 2. 并行执行分析 Agents
            tasks = []
            
            if self.alpha_agent:
                tasks.append(self._run_alpha(ticker))
                
            if self.technical_agent:
                tasks.append(self._run_technical(ticker, prices_df))
            
            # 执行并收集结果
            agent_results = await asyncio.gather(*tasks, return_exceptions=True)
            
            for result in agent_results:
                if isinstance(result, Exception):
                    results['errors'].append(str(result))
                elif isinstance(result, Signal):
                    results['signals'].append(result)
                    logger.info(f"   [{result.agent_name}] {result.signal_type.value} (置信度: {result.confidence:.2f})")
            
            # 3. 风险评估
            logger.info("⚠️ 风险评估...")
            risk_signal = await self.risk_agent.analyze(ticker, {
                'signals': results['signals'],
                'prices': prices_df
            })
            results['signals'].append(risk_signal)
            results['risk'] = risk_signal.to_dict()
            logger.info(f"   [Risk] 建议仓位: {risk_signal.metadata.get('position_pct', 0):.1%}")
            
            # 4. 最终决策
            if self.portfolio_agent:
                logger.info("🤖 LLM 综合决策...")
                final_signal = await self.portfolio_agent.analyze(ticker, {
                    'signals': results['signals']
                })
                results['final_decision'] = final_signal.to_dict()
                logger.info(f"   [Portfolio] {final_signal.signal_type.value} - {final_signal.reasoning[:50]}...")
            else:
                # 简单综合
                results['final_decision'] = self._simple_combine(results['signals'])
            
            logger.success(f"✅ 分析完成: {ticker}")
            
        except Exception as e:
            logger.error(f"❌ 分析失败: {e}")
            results['errors'].append(str(e))
            
        finally:
            if self.data_loader:
                self.data_loader.close()
                
        return results
    
    async def _run_alpha(self, ticker: str) -> Signal:
        """运行因子挖掘"""
        return await self.alpha_agent.analyze(ticker, {
            'iterations': self.factor_iterations
        })
    
    async def _run_technical(self, ticker: str, prices_df: pd.DataFrame) -> Signal:
        """运行技术分析"""
        return await self.technical_agent.analyze(ticker, {
            'prices': prices_df
        })
    
    def _simple_combine(self, signals: List[Signal]) -> Dict[str, Any]:
        """简单信号综合（无 LLM 时）"""
        if not signals:
            return {'decision': 'hold', 'confidence': 0}
            
        avg_score = sum(s.score for s in signals) / len(signals)
        
        if avg_score > 0.3:
            decision = 'buy'
        elif avg_score < -0.3:
            decision = 'sell'
        else:
            decision = 'hold'
            
        return {
            'decision': decision,
            'confidence': abs(avg_score),
            'avg_score': avg_score
        }


async def run_analysis(ticker: str, **kwargs) -> Dict[str, Any]:
    """便捷函数：运行完整分析"""
    orchestrator = AgentOrchestrator(**kwargs)
    return await orchestrator.analyze(ticker)
