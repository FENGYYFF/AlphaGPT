"""
AlphaGPT A股量化引擎

基于 Transformer + 强化学习的自动因子挖掘系统
"""

from .config import QuantConfig
from .model import AlphaGPT
from .miner import DeepQuantMiner
from .backtest import Backtest

__all__ = ['QuantConfig', 'AlphaGPT', 'DeepQuantMiner', 'Backtest']
