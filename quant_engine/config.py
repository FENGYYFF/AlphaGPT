"""
配置参数模块

集中管理所有可配置参数
"""
import os
import torch
from dataclasses import dataclass
from typing import Optional


@dataclass
class QuantConfig:
    """量化引擎配置类"""
    
    # ========== 数据配置 ==========
    TUSHARE_TOKEN: str = os.getenv('TUSHARE_TOKEN', '20af39742f461b1edc79ff0aec09c8940265babe0c6733e7bf358078')
    
    # 默认标的：国债 ETF（流动性好、费率低）
    DEFAULT_TICKER: str = '511260.SH'
    
    # 时间范围
    TRAIN_START_DATE: str = '20150101'
    # TRAIN_END_DATE 已被逻辑弃用，主要由 split_idx 控制
    # TEST_END_DATE 动态获取当天
    from datetime import datetime
    TEST_END_DATE: str = datetime.now().strftime('%Y%m%d')
    
    # MongoDB 配置
    MONGO_URI: str = os.getenv('MONGO_URI', 'mongodb://localhost:27017')
    MONGO_DB_NAME: str = 'alphagpt_astock'
    
    # ========== 模型配置 ==========
    BATCH_SIZE: int = 1024
    TRAIN_ITERATIONS: int = 400
    MAX_SEQ_LEN: int = 8  # 公式最大长度
    
    # 模型架构
    D_MODEL: int = 64
    N_HEAD: int = 4
    N_LAYER: int = 2
    
    # ========== 回测配置 ==========
    COST_RATE: float = 0.0005  # 双边费率 0.05%
    TRAIN_SPLIT_RATIO: float = 0.8  # 80% 训练，20% 测试
    
    # ========== 设备配置 ==========
    DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # ========== 缓存配置 ==========
    USE_MONGO_CACHE: bool = True
    CACHE_EXPIRE_DAYS: int = 1  # 缓存过期天数
    
    def __post_init__(self):
        """初始化后配置"""
        torch.set_float32_matmul_precision('high')
        
    @classmethod
    def from_env(cls) -> 'QuantConfig':
        """从环境变量加载配置"""
        return cls(
            TUSHARE_TOKEN=os.getenv('TUSHARE_TOKEN', cls.TUSHARE_TOKEN),
            MONGO_URI=os.getenv('MONGO_URI', cls.MONGO_URI),
        )


# 全局配置实例
config = QuantConfig()
