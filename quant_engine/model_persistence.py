"""
模型持久化模块
负责保存和加载训练好的因子模型及 LightGBM 模型
"""
import os
import json
import torch
import shutil
from typing import List, Dict, Any
from loguru import logger
from dataclasses import asdict

from .factor_pool import Factor
from .lgbm_combiner import LGBMFactorCombiner

class ModelPersister:
    """模型持久化管理器"""
    
    METADATA_FILE = "metadata.json"
    LGBM_FILE = "lgbm_model.txt"
    
    def __init__(self):
        pass
        
    def save(self, 
             path: str, 
             ticker: str,
             factors: List[Factor], 
             lgbm_combiner: LGBMFactorCombiner = None,
             weights: list = None):
        """
        保存模型到指定目录
        
        Args:
            path: 保存目录路径
            ticker: 股票代码
            factors: 因子列表
            lgbm_combiner: LightGBM 合成器实例
            weights: 线性权重 (如果不使用 LGBM)
        """
        if os.path.exists(path):
            shutil.rmtree(path)
        os.makedirs(path)
        
        # 1. 准备 Metadata
        factor_data = []
        for f in factors:
            factor_data.append({
                'formula': f.formula,
                'tokens': f.tokens,
                'sortino': f.sortino
            })
            
        metadata = {
            'ticker': ticker,
            'factors': factor_data,
            'weights': weights,
            'use_lgbm': lgbm_combiner is not None
        }
        
        # 保存 Metadata
        with open(os.path.join(path, self.METADATA_FILE), 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=4, ensure_ascii=False)
            
        # 2. 保存 LightGBM 模型
        if lgbm_combiner:
            lgbm_combiner.save_model(os.path.join(path, self.LGBM_FILE))
            
        logger.success(f"💾 模型已保存: {path}")
        
    def load(self, path: str) -> Dict[str, Any]:
        """
        加载模型
        
        Returns:
            Dict containing:
            - ticker
            - factors (list of dicts with formula, tokens)
            - weights
            - lgbm_combiner (loaded instance or None)
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"模型目录不存在: {path}")
            
        # 1. 加载 Metadata
        meta_path = os.path.join(path, self.METADATA_FILE)
        with open(meta_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
            
        # 2. 加载 LightGBM
        lgbm_combiner = None
        if metadata.get('use_lgbm'):
            lgbm_path = os.path.join(path, self.LGBM_FILE)
            if os.path.exists(lgbm_path):
                lgbm_combiner = LGBMFactorCombiner()
                lgbm_combiner.load_model(lgbm_path)
            else:
                logger.warning("Metadata 指示使用 LightGBM，但未找到模型文件")
                
        return {
            'ticker': metadata['ticker'],
            'factors': metadata['factors'],
            'weights': metadata['weights'],
            'lgbm_combiner': lgbm_combiner
        }
