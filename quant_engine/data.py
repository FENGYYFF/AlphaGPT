"""
FinLab-style Data API
提供类似 finlab.data.get() 的简洁数据访问接口
"""
import pandas as pd
from typing import Optional, Union, List
from .data_loader import DataLoader
from .config import config

# Global cache for DataLoader instance
_loader = None

def _get_loader(ticker: str = None) -> DataLoader:
    global _loader
    if _loader is None:
        _loader = DataLoader(ticker=ticker)
    elif ticker and _loader.ticker != ticker:
        # Switch ticker if needed (though usually we stick to one ticker context)
        _loader = DataLoader(ticker=ticker)
    return _loader

def get(dataset: str, ticker: str = None) -> Union[pd.DataFrame, pd.Series]:
    """
    获取数据
    
    Args:
        dataset: 数据集标识符 (e.g. "price:close", "price:vol")
        ticker: 股票代码 (可选)
        
    Returns:
        pd.DataFrame or pd.Series
    
    Examples:
        >>> close = data.get("price:close")
        >>> vol = data.get("price:vol")
    """
    loader = _get_loader(ticker)
    df = loader.load()
    
    # 解析 dataset 字符串 "table:column"
    if ":" in dataset:
        table, col = dataset.split(":")
    else:
        table = "price"
        col = dataset
        
    #目前只支持 price 表
    if table == "price":
        # 映射列名
        col_map = {
            "收盘价": "close",
            "开盘价": "open",
            "最高价": "high",
            "最低价": "low",
            "成交量": "vol",
            "成交股数": "vol",
            "open": "open",
            "high": "high",
            "low": "low",
            "close": "close",
            "vol": "vol",
            "volume": "vol"
        }
        
        target_col = col_map.get(col, col)
        
        if target_col in df.columns:
            # 设 index 为 trade_date 方便时序操作
            if 'trade_date' in df.columns:
               res = df.set_index('trade_date')[target_col]
               res.index = pd.to_datetime(res.index)
               return res
            return df[target_col]
    
    raise ValueError(f"Unknown dataset or column: {dataset}")

def set_universe(ticker: str):
    """设置全局股票代码"""
    global _loader
    _loader = DataLoader(ticker=ticker)

def universe(ticker: str):
    """Context manager for setting universe (simplified)"""
    class UniverseContext:
        def __init__(self, t):
            self.t = t
            self.old_loader = None
            
        def __enter__(self):
            global _loader
            self.old_loader = _loader
            _loader = DataLoader(ticker=self.t)
            
        def __exit__(self, exc_type, exc_val, exc_tb):
            global _loader
            _loader = self.old_loader
            
    return UniverseContext(ticker)
