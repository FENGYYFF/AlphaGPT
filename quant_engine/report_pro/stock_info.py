"""
股票信息获取模块

使用 akshare 免费接口获取股票基本信息
支持文件缓存，避免重复请求
"""

import os
import json
import akshare as ak
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Optional
from dataclasses import dataclass, asdict
from loguru import logger


# 缓存目录
CACHE_DIR = os.path.join(os.path.dirname(__file__), '..', '..', '.cache', 'stock_info')


@dataclass
class StockInfo:
    """股票基本信息"""
    code: str                     # 股票代码
    name: str                     # 股票名称
    industry: str                 # 所属行业
    market_cap: float             # 总市值 (亿元)
    circulating_cap: float        # 流通市值 (亿元)
    pe_ratio: float               # 市盈率 (动态)
    pb_ratio: float               # 市净率
    high_52w: float               # 52周最高
    low_52w: float                # 52周最低
    avg_volume: float             # 日均成交额 (亿元)
    listing_date: str             # 上市日期
    cached_at: str = ''           # 缓存时间


class StockInfoFetcher:
    """
    股票信息获取器
    
    使用 akshare 免费接口 + 本地文件缓存
    缓存有效期: 1天
    """
    
    def __init__(self, cache_days: int = 1):
        self._memory_cache: Dict[str, StockInfo] = {}
        self._cache_days = cache_days
        os.makedirs(CACHE_DIR, exist_ok=True)
    
    def get_info(self, ticker: str) -> StockInfo:
        """
        获取股票基本信息
        
        优先级: 内存缓存 -> 文件缓存 -> API请求
        
        Args:
            ticker: 股票代码 (如 000063, 600519)
            
        Returns:
            StockInfo 数据类
        """
        # 清理代码格式
        code = ticker.split('.')[0]
        
        # 1. 检查内存缓存
        if code in self._memory_cache:
            return self._memory_cache[code]
        
        # 2. 检查文件缓存
        cached = self._load_from_cache(code)
        if cached:
            self._memory_cache[code] = cached
            return cached
        
        # 3. 从 API 获取
        info = self._fetch_from_api(code)
        
        # 4. 保存到缓存
        self._save_to_cache(code, info)
        self._memory_cache[code] = info
        
        return info
    
    def _load_from_cache(self, code: str) -> Optional[StockInfo]:
        """从文件缓存加载"""
        cache_file = os.path.join(CACHE_DIR, f"{code}.json")
        
        if not os.path.exists(cache_file):
            return None
        
        try:
            with open(cache_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 检查是否过期
            cached_at = datetime.fromisoformat(data.get('cached_at', '2000-01-01'))
            if datetime.now() - cached_at > timedelta(days=self._cache_days):
                logger.debug(f"缓存已过期: {code}")
                return None
            
            logger.debug(f"从文件缓存加载: {code}")
            return StockInfo(**data)
            
        except Exception as e:
            logger.warning(f"读取缓存失败 {code}: {e}")
            return None
    
    def _save_to_cache(self, code: str, info: StockInfo):
        """保存到文件缓存"""
        cache_file = os.path.join(CACHE_DIR, f"{code}.json")
        
        try:
            info.cached_at = datetime.now().isoformat()
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(asdict(info), f, ensure_ascii=False, indent=2)
            logger.debug(f"已缓存股票信息: {code}")
        except Exception as e:
            logger.warning(f"保存缓存失败 {code}: {e}")
    
    def _fetch_from_api(self, code: str) -> StockInfo:
        """从 akshare API 获取股票信息"""
        info = StockInfo(
            code=code,
            name=code,
            industry='--',
            market_cap=0.0,
            circulating_cap=0.0,
            pe_ratio=0.0,
            pb_ratio=0.0,
            high_52w=0.0,
            low_52w=0.0,
            avg_volume=0.0,
            listing_date='--'
        )
        
        try:
            # 使用 stock_individual_info_em 获取个股信息（快速，只请求单只股票）
            stock_info = ak.stock_individual_info_em(symbol=code)
            if stock_info is not None and not stock_info.empty:
                info_dict = dict(zip(stock_info['item'], stock_info['value']))
                
                info.name = info_dict.get('股票简称', code)
                info.industry = info_dict.get('行业', '--')
                
                # 解析市值
                total_mv = info_dict.get('总市值', '0')
                info.market_cap = self._parse_value(total_mv)
                
                circulating_mv = info_dict.get('流通市值', '0')
                info.circulating_cap = self._parse_value(circulating_mv)
                
                info.listing_date = info_dict.get('上市时间', '--')
                
                # PE/PB 也从个股信息获取
                info.pe_ratio = self._safe_float(info_dict.get('市盈率(动态)', 0))
                info.pb_ratio = self._safe_float(info_dict.get('市净率', 0))
            
            logger.debug(f"API获取股票信息: {code} - {info.name}")
            
        except Exception as e:
            logger.warning(f"获取股票信息失败 {code}: {e}")
        
        return info
    
    def get_52w_range(self, ticker: str, prices_df: pd.DataFrame) -> tuple:
        """
        计算52周价格范围
        
        Args:
            ticker: 股票代码
            prices_df: 价格数据 DataFrame
            
        Returns:
            (52周最低, 52周最高)
        """
        try:
            # 取最近252个交易日的数据
            recent = prices_df.tail(252)
            if len(recent) > 0:
                low_52w = recent['low'].min()
                high_52w = recent['high'].max()
                return low_52w, high_52w
        except Exception as e:
            logger.warning(f"计算52周范围失败: {e}")
        
        return 0.0, 0.0
    
    def get_avg_turnover(self, prices_df: pd.DataFrame) -> float:
        """
        计算日均成交额
        
        Args:
            prices_df: 价格数据 DataFrame
            
        Returns:
            日均成交额 (亿元)
        """
        try:
            # 计算成交额 = 成交量 * 平均价格
            if 'vol' in prices_df.columns:
                avg_price = (prices_df['high'] + prices_df['low']) / 2
                turnover = prices_df['vol'] * avg_price
                return turnover.mean() / 1e8  # 转换为亿元
            elif 'amount' in prices_df.columns:
                return prices_df['amount'].mean() / 1e8
        except Exception as e:
            logger.warning(f"计算日均成交额失败: {e}")
        
        return 0.0
    
    def _parse_value(self, value_str: str) -> float:
        """解析带单位的数值 (如 '1234亿')"""
        try:
            if isinstance(value_str, (int, float)):
                return float(value_str) / 1e8  # 假设原始单位是元
            
            value_str = str(value_str).strip()
            
            # 处理单位
            multipliers = {'万': 1e4, '亿': 1e8, '万亿': 1e12}
            
            for unit, mult in multipliers.items():
                if unit in value_str:
                    num = float(value_str.replace(unit, '').replace(',', ''))
                    return num * mult / 1e8  # 返回亿元
            
            # 无单位，假设是元
            return float(value_str.replace(',', '')) / 1e8
            
        except:
            return 0.0
    
    def _safe_float(self, value) -> float:
        """安全转换为浮点数"""
        try:
            if pd.isna(value) or value == '--' or value == '':
                return 0.0
            return float(value)
        except:
            return 0.0


def format_market_cap(value: float) -> str:
    """
    格式化市值显示
    
    Args:
        value: 市值 (亿元)
        
    Returns:
        格式化后的字符串
    """
    if value >= 10000:
        return f"{value / 10000:.2f} 万亿"
    elif value >= 1:
        return f"{value:.2f} 亿"
    elif value > 0:
        return f"{value * 10000:.2f} 万"
    else:
        return "--"


def format_number(value: float, precision: int = 2) -> str:
    """格式化数字显示"""
    if value == 0 or pd.isna(value):
        return "--"
    return f"{value:.{precision}f}"
