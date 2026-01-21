"""
专业级回测报告模块

提供增强的指标计算、可视化图表和专业报告生成功能
使用 akshare 免费数据源
"""

from .generator import ProReportGenerator
from .metrics import ExtendedMetrics, ExtendedMetricsResult, calculate_rolling_metrics
from .stock_info import StockInfoFetcher, StockInfo, format_market_cap, format_number

try:
    from .charts import EnhancedCharts, PLOTLY_AVAILABLE
except ImportError:
    EnhancedCharts = None
    PLOTLY_AVAILABLE = False

__all__ = [
    'ProReportGenerator',
    'ExtendedMetrics',
    'ExtendedMetricsResult',
    'calculate_rolling_metrics',
    'EnhancedCharts',
    'StockInfoFetcher',
    'StockInfo',
    'format_market_cap',
    'format_number',
    'PLOTLY_AVAILABLE'
]
