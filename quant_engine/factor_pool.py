"""
因子池模块

创建和管理多个候选因子
"""
import torch
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass
from loguru import logger

from .miner import DeepQuantMiner
from .config import config


@dataclass
class Factor:
    """因子数据结构"""
    tokens: List[int]       # token 序列
    formula: str            # 可读公式
    values: torch.Tensor    # 因子值序列
    sortino: float          # 训练集 Sortino


class FactorPool:
    """
    因子池
    
    挖掘并管理多个低相关性的候选因子
    """
    
    def __init__(
        self,
        ticker: str,
        pool_size: int = 10,
        correlation_threshold: float = 0.7,
        iterations_per_factor: int = 50
    ):
        """
        Args:
            ticker: 股票代码
            pool_size: 因子池大小
            correlation_threshold: 相关性阈值，低于此值才能入池
            iterations_per_factor: 每个因子的训练迭代次数
        """
        self.ticker = ticker
        self.pool_size = pool_size
        self.corr_threshold = correlation_threshold
        self.iterations = iterations_per_factor
        
        self.factors: List[Factor] = []
        self.miner: Optional[DeepQuantMiner] = None
        
    def build(self) -> List[Factor]:
        """
        构建因子池
        
        Returns:
            因子列表
        """
        logger.info(f"🏗️ 开始构建因子池: 目标 {self.pool_size} 个因子")
        
        # 初始化挖掘器
        self.miner = DeepQuantMiner(ticker=self.ticker, use_mongo=True)
        self.miner.prepare_data()
        
        attempts = 0
        max_attempts = self.pool_size * 5  # 最多尝试次数
        
        while len(self.factors) < self.pool_size and attempts < max_attempts:
            attempts += 1
            logger.info(f"  尝试 {attempts}: 已有 {len(self.factors)} 个因子")
            
            # 重置挖掘器状态
            self.miner.best_sortino = -10.0
            self.miner.best_formula_tokens = None
            
            # 训练寻找一个因子
            self.miner.train(iterations=self.iterations, show_progress=False)
            
            if self.miner.best_formula_tokens is None:
                continue
                
            # 计算因子值
            factor_values = self.miner.execute_formula(self.miner.best_formula_tokens)
            if factor_values is None:
                continue
            
            # 检查与已有因子的相关性
            if self._is_uncorrelated(factor_values):
                new_factor = Factor(
                    tokens=self.miner.best_formula_tokens,
                    formula=self.miner.decode_formula(),
                    values=factor_values,
                    sortino=self.miner.best_sortino
                )
                self.factors.append(new_factor)
                logger.success(f"  ✅ 因子 {len(self.factors)}: {new_factor.formula} (Sortino: {new_factor.sortino:.2f})")
            else:
                logger.debug(f"  ❌ 因子相关性过高，跳过")
        
        logger.info(f"🏁 因子池构建完成: {len(self.factors)} 个因子")
        return self.factors
    
    def _is_uncorrelated(self, new_factor: torch.Tensor) -> bool:
        """检查新因子是否与已有因子低相关"""
        if len(self.factors) == 0:
            return True
        
        new_np = new_factor.cpu().numpy()
        new_np = np.nan_to_num(new_np, nan=0.0)
        
        for existing in self.factors:
            existing_np = existing.values.cpu().numpy()
            existing_np = np.nan_to_num(existing_np, nan=0.0)
            
            # 计算相关系数
            if len(new_np) != len(existing_np):
                min_len = min(len(new_np), len(existing_np))
                new_np = new_np[:min_len]
                existing_np = existing_np[:min_len]
            
            corr = np.corrcoef(new_np, existing_np)[0, 1]
            
            if abs(corr) > self.corr_threshold:
                return False
        
        return True
    
    def get_factor_matrix(self) -> torch.Tensor:
        """
        获取因子矩阵
        
        Returns:
            (time_steps, num_factors) 的张量
        """
        if not self.factors:
            raise ValueError("因子池为空")
        
        # 对齐长度
        min_len = min(len(f.values) for f in self.factors)
        
        matrix = torch.stack([f.values[:min_len] for f in self.factors], dim=1)
        return matrix
    
    def get_target_returns(self) -> torch.Tensor:
        """获取目标收益率"""
        if self.miner is None:
            raise ValueError("请先调用 build()")
        return self.miner.target_ret
    
    def get_split_idx(self) -> int:
        """获取训练/测试分割点"""
        if self.miner is None:
            raise ValueError("请先调用 build()")
        return self.miner.split_idx
    
    def get_prices_df(self):
        """获取价格数据"""
        if self.miner is None:
            raise ValueError("请先调用 build()")
        return self.miner.loader.df
    
    def close(self):
        """关闭资源"""
        if self.miner:
            self.miner.close()
