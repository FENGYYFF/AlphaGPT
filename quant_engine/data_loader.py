"""
数据加载器模块

支持 akshare 免费数据源 + MongoDB/文件缓存
"""
import os
import pandas as pd
import akshare as ak
from datetime import datetime, timedelta
from typing import Optional
from loguru import logger

try:
    from pymongo import MongoClient
    MONGO_AVAILABLE = True
except ImportError:
    MONGO_AVAILABLE = False
    logger.warning("pymongo 未安装，将使用文件缓存")

from .config import config


def convert_stock_code(symbol: str) -> str:
    """
    转换股票代码为带市场前缀的格式（akshare 需要）
    
    Examples:
        600519 -> sh600519
        000001 -> sz000001
        511260 -> sh511260
    """
    # 已经带有前缀
    if symbol.startswith(('sh', 'sz', 'bj')):
        return symbol.lower()
    
    # 去除可能的后缀 (.SH, .SZ)
    pure_code = symbol.split('.')[0]
    
    # 根据代码规则判断市场
    if pure_code.startswith('6') or pure_code.startswith('5'):
        return f'sh{pure_code}'  # 上海市场 (6开头股票，5开头ETF)
    elif pure_code.startswith(('0', '3', '1')):
        return f'sz{pure_code}'  # 深圳市场 (0/3开头股票，1开头ETF)
    elif pure_code.startswith('4') or pure_code.startswith('8'):
        return f'bj{pure_code}'  # 北京市场
    else:
        return f'sh{pure_code}'  # 默认上海


class DataLoader:
    """
    A 股数据加载器
    
    支持：
    - akshare 免费数据源
    - MongoDB 缓存（可选）
    - 本地 Parquet 文件缓存（备选）
    """
    
    def __init__(self, ticker: str = None, use_mongo: bool = None):
        """
        Args:
            ticker: 股票/ETF 代码（如 600519、511260.SH）
            use_mongo: 是否使用 MongoDB 缓存
        """
        self.ticker = ticker or config.DEFAULT_TICKER
        self.use_mongo = use_mongo if use_mongo is not None else (config.USE_MONGO_CACHE and MONGO_AVAILABLE)
        
        # 初始化 MongoDB
        self.mongo_client = None
        self.db = None
        if self.use_mongo:
            try:
                self.mongo_client = MongoClient(config.MONGO_URI, serverSelectionTimeoutMS=3000)
                self.mongo_client.server_info()  # 测试连接
                self.db = self.mongo_client[config.MONGO_DB_NAME]
                logger.info(f"MongoDB 连接成功: {config.MONGO_URI}")
            except Exception as e:
                logger.warning(f"MongoDB 连接失败，使用文件缓存: {e}")
                self.use_mongo = False
                
        self.df = None
        self.dates = None
        self.stock_name = None  # 股票名称
        
    def get_stock_name(self) -> str:
        """获取股票名称"""
        if self.stock_name:
            return self.stock_name
        
        try:
            # 使用 akshare 获取股票信息
            stock_info = ak.stock_individual_info_em(symbol=self.ticker.split('.')[0])
            if stock_info is not None and not stock_info.empty:
                name_row = stock_info[stock_info['item'] == '股票简称']
                if not name_row.empty:
                    self.stock_name = name_row['value'].values[0]
                    return self.stock_name
        except Exception as e:
            logger.debug(f"获取股票名称失败: {e}")
        
        # 返回代码作为备选
        self.stock_name = self.ticker.split('.')[0]
        return self.stock_name
        
    def load(
        self,
        start_date: str = None,
        end_date: str = None,
        force_refresh: bool = False
    ) -> pd.DataFrame:
        """
        加载数据
        
        Args:
            start_date: 开始日期 YYYYMMDD 或 YYYY-MM-DD
            end_date: 结束日期 YYYYMMDD 或 YYYY-MM-DD
            force_refresh: 强制刷新缓存
            
        Returns:
            DataFrame 包含 OHLCV 数据
        """
        start_date = start_date or config.TRAIN_START_DATE
        end_date = end_date or config.TEST_END_DATE
        
        # 统一日期格式
        start_date = start_date.replace('-', '')
        end_date = end_date.replace('-', '')
        
        cache_key = f"{self.ticker}_{start_date}_{end_date}"
        
        # 1. 尝试从缓存加载
        if not force_refresh:
            df = self._load_from_cache(cache_key)
            if df is not None and not df.empty:
                logger.info(f"从缓存加载数据: {len(df)} 条记录")
                self.df = df
                self.dates = pd.to_datetime(df['trade_date'])
                return df
        
        # 2. 从 akshare 获取（免费）
        logger.info(f"🌐 从 akshare 获取 {self.ticker} 数据...")
        df = self._fetch_from_akshare(start_date, end_date)
        
        if df is None or df.empty:
            raise ValueError(f"未获取到 {self.ticker} 的数据，请检查代码是否正确")
        
        # 3. 保存到缓存
        self._save_to_cache(cache_key, df)
        
        self.df = df
        self.dates = pd.to_datetime(df['trade_date'])
        
        logger.success(f"✅ 数据加载完成: {len(df)} 条记录")
        return df
    
    def _fetch_from_akshare(self, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """从 akshare 获取数据（免费）"""
        try:
            # 转换代码格式
            prefixed_symbol = convert_stock_code(self.ticker)
            logger.info(f"使用代码: {prefixed_symbol}")
            
            # 使用 akshare 获取日线数据
            df = ak.stock_zh_a_daily(
                symbol=prefixed_symbol,
                start_date=start_date,
                end_date=end_date,
                adjust="qfq"  # 前复权
            )
            
            if df is not None and not df.empty:
                # 重命名列以匹配原有格式
                df = df.rename(columns={
                    'date': 'trade_date',
                    'open': 'open',
                    'high': 'high',
                    'low': 'low',
                    'close': 'close',
                    'volume': 'vol'
                })
                
                # 确保日期格式统一
                df['trade_date'] = pd.to_datetime(df['trade_date']).dt.strftime('%Y%m%d')
                df = df.sort_values('trade_date').reset_index(drop=True)
                
                logger.info(f"akshare 获取成功: {len(df)} 条记录")
                return df
                
        except Exception as e:
            logger.error(f"akshare 获取失败: {e}")
            
        return None
    
    def _load_from_cache(self, cache_key: str) -> Optional[pd.DataFrame]:
        """从缓存加载"""
        if self.use_mongo:
            return self._load_from_mongo(cache_key)
        else:
            return self._load_from_file(cache_key)
    
    def _save_to_cache(self, cache_key: str, df: pd.DataFrame):
        """保存到缓存"""
        if self.use_mongo:
            self._save_to_mongo(cache_key, df)
        else:
            self._save_to_file(cache_key, df)
    
    def _load_from_mongo(self, cache_key: str) -> Optional[pd.DataFrame]:
        """从 MongoDB 加载"""
        try:
            collection = self.db['ohlcv_cache']
            doc = collection.find_one({'_id': cache_key})
            
            if doc:
                # 检查是否过期
                cached_at = doc.get('cached_at', datetime.min)
                if datetime.now() - cached_at < timedelta(days=config.CACHE_EXPIRE_DAYS):
                    return pd.DataFrame(doc['data'])
                    
        except Exception as e:
            logger.warning(f"MongoDB 读取失败: {e}")
            
        return None
    
    def _save_to_mongo(self, cache_key: str, df: pd.DataFrame):
        """保存到 MongoDB"""
        try:
            collection = self.db['ohlcv_cache']
            doc = {
                '_id': cache_key,
                'data': df.to_dict('records'),
                'cached_at': datetime.now()
            }
            collection.replace_one({'_id': cache_key}, doc, upsert=True)
            logger.info(f"数据已缓存到 MongoDB: {cache_key}")
            
        except Exception as e:
            logger.warning(f"MongoDB 写入失败: {e}")
    
    def _load_from_file(self, cache_key: str) -> Optional[pd.DataFrame]:
        """从文件加载"""
        cache_path = f"cache_{cache_key}.parquet"
        if os.path.exists(cache_path):
            # 检查是否过期
            mtime = datetime.fromtimestamp(os.path.getmtime(cache_path))
            if datetime.now() - mtime < timedelta(days=config.CACHE_EXPIRE_DAYS):
                return pd.read_parquet(cache_path)
        return None
    
    def _save_to_file(self, cache_key: str, df: pd.DataFrame):
        """保存到文件"""
        cache_path = f"cache_{cache_key}.parquet"
        df.to_parquet(cache_path)
        logger.info(f"数据已缓存到文件: {cache_path}")
    
    def close(self):
        """关闭连接"""
        if self.mongo_client:
            self.mongo_client.close()
