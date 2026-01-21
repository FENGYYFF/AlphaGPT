import lightgbm as lgb
import pandas as pd
import numpy as np
import torch
from loguru import logger
from typing import Tuple, List, Dict

class LGBMFactorCombiner:
    """
    基于 LightGBM 的因子合成器
    此模块用于替代简单的线性回归，捕捉因子间的非线性关系。
    """
    
    def __init__(
        self,
        max_depth: int = 3,
        learning_rate: float = 0.05,
        n_estimators: int = 150,
        early_stopping_rounds: int = 20,
        split_ratio: float = 0.8
    ):
        """
        Args:
            max_depth: 树深度限制 (防止过拟合, 建议 3-4)
            learning_rate: 学习率 (建议较小值, 如 0.05)
            n_estimators: 树的数量
            early_stopping_rounds: 早停轮数
            split_ratio: 训练集占比 (剩余为验证集)
        """
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.early_stopping_rounds = early_stopping_rounds
        self.split_ratio = split_ratio
        
        self.model = None
        self.feature_importance = None
        self.eval_result = {}
        
    def train(self, factor_matrix: torch.Tensor, target_ret: torch.Tensor) -> float:
        """
        训练 LightGBM 模型
        
        Args:
            factor_matrix: (T, N) 因子矩阵
            target_ret: (T,) 目标收益率
            
        Returns:
            val_score: 验证集上的评估分数 (负 MSE 或其他 metric)
        """
        # 1. 数据准备 (Torch to Numpy)
        X = factor_matrix.cpu().numpy()
        y = target_ret.cpu().numpy()
        
        # 2. 严格的时间序列切分 (Time Series Split)
        # 严禁 shuffle !!
        split_idx = int(len(X) * self.split_ratio)
        
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        logger.info(f"LightGBM Training: Train size={len(X_train)}, Val size={len(X_val)}")
        
        # 3. 构建 Dataset
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
        # 4. 参数配置
        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'max_depth': self.max_depth,
            'learning_rate': self.learning_rate,
            'feature_fraction': 0.8, # 随机选部分特征
            'bagging_fraction': 0.8, # 随机选部分数据
            'bagging_freq': 5,
            'verbosity': -1,
            'n_jobs': -1,
            'seed': 42
        }
        
        # 5. 训练
        callbacks = [
            lgb.early_stopping(stopping_rounds=self.early_stopping_rounds),
            lgb.log_evaluation(period=0) # 不在控制台刷屏
        ]
        
        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=self.n_estimators,
            valid_sets=[train_data, val_data],
            valid_names=['train', 'valid'],
            callbacks=callbacks
        )
        
        # 6. 记录 Feature Importance
        # gain: 特征在分裂中带来的增益总和 (更准确)
        # split: 特征被用于分裂的次数
        importance = self.model.feature_importance(importance_type='gain')
        # 归一化
        importance = importance / (importance.sum() + 1e-9)
        self.feature_importance = importance
        
        best_score = self.model.best_score['valid']['rmse']
        logger.info(f"LightGBM Best RMSE: {best_score:.6f} (Iter: {self.model.best_iteration})")
        
        return best_score
        
    def predict(self, factor_matrix: torch.Tensor) -> torch.Tensor:
        """
        生成预测信号
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")
            
        X = factor_matrix.cpu().numpy()
        preds = self.model.predict(X, num_iteration=self.model.best_iteration)
        
        return torch.tensor(preds, dtype=torch.float32, device=factor_matrix.device)
        
    def get_feature_importance(self) -> np.ndarray:
        return self.feature_importance
        
    def save_model(self, path: str):
        """保存模型"""
        if self.model is None:
            raise ValueError("Model not trained yet!")
        self.model.save_model(path)
        
    def load_model(self, path: str):
        """加载模型"""
        self.model = lgb.Booster(model_file=path)
        # 恢复 feature_importance (approximation)
        importance = self.model.feature_importance(importance_type='gain')
        self.feature_importance = importance / (importance.sum() + 1e-9)
