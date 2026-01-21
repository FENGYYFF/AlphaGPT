"""
增强图表生成模块

使用 Plotly 创建专业级可视化图表
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from loguru import logger

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    logger.warning("plotly 未安装")


class EnhancedCharts:
    """
    增强图表生成器
    
    生成专业级金融可视化图表
    """
    
    # 专业金融配色
    COLORS = {
        'profit': '#00c853',       # 盈利绿
        'loss': '#ff5252',         # 亏损红
        'primary': '#00d4ff',      # 主色调青
        'secondary': '#f0b90b',    # 金色点缀
        'bg': '#161b22',           # 卡片背景
        'grid': '#30363d',         # 网格线
        'text': '#e6edf3',         # 主文字
        'muted': '#7d8590',        # 次要文字
        'drawdown': '#ff6b6b',     # 回撤红
        'benchmark': '#888888',    # 基准灰
    }
    
    def __init__(self):
        if not PLOTLY_AVAILABLE:
            raise ImportError("请安装 plotly: pip install plotly")
    
    def create_main_chart(
        self,
        ticker: str,
        prices_df: pd.DataFrame,
        factor: np.ndarray,
        trades: List[Dict],
        equity_curve: np.ndarray,
        benchmark_equity: Optional[np.ndarray] = None,
        train_split: int = 0
    ) -> str:
        """
        创建主图表 (4子图布局)
        
        包含:
        1. K线图 + 买卖点
        2. 净值曲线 + 基准对比
        3. 回撤曲线
        4. 因子信号
        """
        test_prices = prices_df.iloc[train_split:].copy().reset_index(drop=True)
        dates = pd.to_datetime(test_prices['trade_date'], format='%Y%m%d')
        
        # 创建4子图布局
        fig = make_subplots(
            rows=4, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.03,
            row_heights=[0.4, 0.25, 0.15, 0.2],
            subplot_titles=[
                '<b>K线图 + 交易信号</b>',
                '<b>策略净值 vs 基准</b>',
                '<b>回撤曲线</b>',
                '<b>因子信号</b>'
            ]
        )
        
        # 1. K线图
        fig.add_trace(
            go.Candlestick(
                x=dates,
                open=test_prices['open'],
                high=test_prices['high'],
                low=test_prices['low'],
                close=test_prices['close'],
                name='K线',
                increasing_line_color=self.COLORS['loss'],  # A股红涨
                decreasing_line_color=self.COLORS['profit'],
                increasing_fillcolor=self.COLORS['loss'],
                decreasing_fillcolor=self.COLORS['profit'],
            ),
            row=1, col=1
        )
        
        # 买卖点标记
        self._add_trade_markers(fig, trades, row=1, col=1)
        
        # 2. 净值曲线
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=equity_curve,
                mode='lines',
                name='策略净值',
                line=dict(color=self.COLORS['primary'], width=2),
                fill='tozeroy',
                fillcolor='rgba(0, 212, 255, 0.1)'
            ),
            row=2, col=1
        )
        
        # 基准对比
        if benchmark_equity is not None:
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=benchmark_equity,
                    mode='lines',
                    name='买入持有',
                    line=dict(color=self.COLORS['benchmark'], width=1, dash='dot')
                ),
                row=2, col=1
            )
        
        # 基准线
        fig.add_hline(y=1.0, line_dash="dash", line_color=self.COLORS['grid'], 
                      row=2, col=1, annotation_text="初始净值")
        
        # 3. 回撤曲线
        drawdown = self._calculate_drawdown(equity_curve)
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=drawdown,
                mode='lines',
                name='回撤',
                line=dict(color=self.COLORS['drawdown'], width=1),
                fill='tozeroy',
                fillcolor='rgba(255, 107, 107, 0.3)'
            ),
            row=3, col=1
        )
        
        fig.add_hline(y=0, line_dash="solid", line_color=self.COLORS['grid'], row=3, col=1)
        
        # 4. 因子信号
        test_factor = factor[train_split:] if len(factor) > train_split else factor
        factor_color = np.where(test_factor > 0, self.COLORS['profit'], self.COLORS['loss'])
        
        fig.add_trace(
            go.Bar(
                x=dates,
                y=test_factor,
                name='因子值',
                marker_color=factor_color.tolist(),
                opacity=0.7
            ),
            row=4, col=1
        )
        
        fig.add_hline(y=0, line_dash="dash", line_color=self.COLORS['grid'], row=4, col=1)
        
        # 布局设置
        fig.update_layout(
            title=dict(
                text=f'<b>{ticker} 量化回测分析</b>',
                font=dict(size=20, color=self.COLORS['text'])
            ),
            height=1000,
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
                font=dict(color=self.COLORS['text'])
            ),
            xaxis_rangeslider_visible=False,
            paper_bgcolor=self.COLORS['bg'],
            plot_bgcolor=self.COLORS['bg'],
            font=dict(family="'Noto Sans SC', sans-serif", color=self.COLORS['text'])
        )
        
        # 统一样式
        for i in range(1, 5):
            fig.update_xaxes(
                gridcolor=self.COLORS['grid'],
                showgrid=True,
                row=i, col=1
            )
            fig.update_yaxes(
                gridcolor=self.COLORS['grid'],
                showgrid=True,
                row=i, col=1
            )
        
        fig.update_yaxes(title_text="价格", row=1, col=1)
        fig.update_yaxes(title_text="净值", row=2, col=1)
        fig.update_yaxes(title_text="回撤%", row=3, col=1)
        fig.update_yaxes(title_text="因子", row=4, col=1)
        fig.update_xaxes(title_text="日期", row=4, col=1)
        
        return fig.to_html(full_html=False, include_plotlyjs='cdn')
    
    def create_monthly_heatmap(
        self,
        dates: pd.Series,
        daily_returns: np.ndarray
    ) -> str:
        """
        创建月度收益热力图
        """
        # 构建DataFrame
        df = pd.DataFrame({
            'date': pd.to_datetime(dates),
            'return': daily_returns
        })
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        
        # 按月汇总
        monthly = df.groupby(['year', 'month'])['return'].apply(
            lambda x: (1 + x).prod() - 1
        ).unstack(fill_value=0) * 100
        
        # 创建热力图
        fig = go.Figure(data=go.Heatmap(
            z=monthly.values,
            x=['1月', '2月', '3月', '4月', '5月', '6月',
               '7月', '8月', '9月', '10月', '11月', '12月'],
            y=monthly.index.astype(str),
            colorscale=[
                [0, self.COLORS['loss']],
                [0.5, '#1a1a2e'],
                [1, self.COLORS['profit']]
            ],
            zmid=0,
            text=np.round(monthly.values, 1),
            texttemplate='%{text}%',
            textfont=dict(size=10),
            hovertemplate='%{y}年%{x}: %{z:.2f}%<extra></extra>',
            colorbar=dict(
                title=dict(text='收益率%', font=dict(color=self.COLORS['text'])),
                tickfont=dict(color=self.COLORS['text'])
            )
        ))
        
        fig.update_layout(
            title=dict(
                text='<b>月度收益热力图</b>',
                font=dict(size=16, color=self.COLORS['text'])
            ),
            height=300,
            paper_bgcolor=self.COLORS['bg'],
            plot_bgcolor=self.COLORS['bg'],
            font=dict(color=self.COLORS['text']),
            xaxis=dict(side='top'),
            yaxis=dict(autorange='reversed')
        )
        
        return fig.to_html(full_html=False, include_plotlyjs=False)
    
    def create_return_distribution(self, daily_returns: np.ndarray) -> str:
        """
        创建日收益分布直方图
        """
        returns_pct = daily_returns * 100
        
        fig = go.Figure()
        
        # 直方图
        fig.add_trace(go.Histogram(
            x=returns_pct,
            nbinsx=50,
            name='日收益分布',
            marker_color=self.COLORS['primary'],
            opacity=0.7
        ))
        
        # 添加均值线
        mean_ret = np.mean(returns_pct)
        fig.add_vline(
            x=mean_ret,
            line_dash="dash",
            line_color=self.COLORS['secondary'],
            annotation_text=f"均值: {mean_ret:.2f}%",
            annotation_position="top"
        )
        
        # 添加零线
        fig.add_vline(x=0, line_dash="solid", line_color=self.COLORS['grid'])
        
        fig.update_layout(
            title=dict(
                text='<b>日收益率分布</b>',
                font=dict(size=16, color=self.COLORS['text'])
            ),
            xaxis_title='日收益率 (%)',
            yaxis_title='频次',
            height=300,
            paper_bgcolor=self.COLORS['bg'],
            plot_bgcolor=self.COLORS['bg'],
            font=dict(color=self.COLORS['text']),
            showlegend=False
        )
        
        fig.update_xaxes(gridcolor=self.COLORS['grid'])
        fig.update_yaxes(gridcolor=self.COLORS['grid'])
        
        return fig.to_html(full_html=False, include_plotlyjs=False)
    
    def create_rolling_sharpe(
        self,
        dates: pd.Series,
        rolling_sharpe: np.ndarray,
        window: int = 30
    ) -> str:
        """
        创建滚动夏普比率图
        """
        dates = pd.to_datetime(dates)
        
        fig = go.Figure()
        
        # 滚动夏普
        fig.add_trace(go.Scatter(
            x=dates,
            y=rolling_sharpe,
            mode='lines',
            name=f'{window}日滚动夏普',
            line=dict(color=self.COLORS['secondary'], width=1.5),
            fill='tozeroy',
            fillcolor='rgba(240, 185, 11, 0.1)'
        ))
        
        # 基准线
        fig.add_hline(y=0, line_dash="solid", line_color=self.COLORS['grid'])
        fig.add_hline(y=1, line_dash="dash", line_color=self.COLORS['profit'],
                      annotation_text="优秀水平")
        fig.add_hline(y=-1, line_dash="dash", line_color=self.COLORS['loss'])
        
        fig.update_layout(
            title=dict(
                text=f'<b>{window}日滚动夏普比率</b>',
                font=dict(size=16, color=self.COLORS['text'])
            ),
            xaxis_title='日期',
            yaxis_title='夏普比率',
            height=250,
            paper_bgcolor=self.COLORS['bg'],
            plot_bgcolor=self.COLORS['bg'],
            font=dict(color=self.COLORS['text']),
            showlegend=False
        )
        
        fig.update_xaxes(gridcolor=self.COLORS['grid'])
        fig.update_yaxes(gridcolor=self.COLORS['grid'])
        
        return fig.to_html(full_html=False, include_plotlyjs=False)
    
    def create_trade_analysis_chart(self, trades: List[Dict]) -> str:
        """
        创建交易分析图 (盈亏分布)
        """
        closed_trades = [t for t in trades if t.get('pnl_pct', 0) != 0]
        
        if not closed_trades:
            return "<p style='color: #7d8590;'>暂无交易记录</p>"
        
        pnls = [t['pnl_pct'] for t in closed_trades]
        colors = [self.COLORS['profit'] if p > 0 else self.COLORS['loss'] for p in pnls]
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            x=list(range(1, len(pnls) + 1)),
            y=pnls,
            marker_color=colors,
            text=[f"{p:+.1f}%" for p in pnls],
            textposition='outside',
            textfont=dict(size=9)
        ))
        
        fig.add_hline(y=0, line_dash="solid", line_color=self.COLORS['grid'])
        
        # 添加平均线
        avg_pnl = np.mean(pnls)
        fig.add_hline(
            y=avg_pnl,
            line_dash="dash",
            line_color=self.COLORS['secondary'],
            annotation_text=f"平均: {avg_pnl:.1f}%"
        )
        
        fig.update_layout(
            title=dict(
                text='<b>逐笔交易收益</b>',
                font=dict(size=16, color=self.COLORS['text'])
            ),
            xaxis_title='交易序号',
            yaxis_title='收益率 (%)',
            height=300,
            paper_bgcolor=self.COLORS['bg'],
            plot_bgcolor=self.COLORS['bg'],
            font=dict(color=self.COLORS['text']),
            showlegend=False
        )
        
        fig.update_xaxes(gridcolor=self.COLORS['grid'])
        fig.update_yaxes(gridcolor=self.COLORS['grid'])
        
        return fig.to_html(full_html=False, include_plotlyjs=False)
    
    def _add_trade_markers(self, fig, trades: List[Dict], row: int, col: int):
        """添加交易标记"""
        buy_dates, buy_prices = [], []
        sell_dates, sell_prices = [], []
        
        for trade in trades:
            trade_date = pd.to_datetime(trade['date'], format='%Y%m%d')
            if trade['action'] == 'BUY':
                buy_dates.append(trade_date)
                buy_prices.append(trade['price'])
            elif trade['action'] == 'SELL':
                sell_dates.append(trade_date)
                sell_prices.append(trade['price'])
        
        if buy_dates:
            fig.add_trace(
                go.Scatter(
                    x=buy_dates,
                    y=buy_prices,
                    mode='markers',
                    marker=dict(
                        symbol='triangle-up',
                        size=12,
                        color=self.COLORS['loss'],
                        line=dict(width=1, color='white')
                    ),
                    name='买入',
                    hovertemplate='买入: ¥%{y:.2f}<extra></extra>'
                ),
                row=row, col=col
            )
        
        if sell_dates:
            fig.add_trace(
                go.Scatter(
                    x=sell_dates,
                    y=sell_prices,
                    mode='markers',
                    marker=dict(
                        symbol='triangle-down',
                        size=12,
                        color=self.COLORS['profit'],
                        line=dict(width=1, color='white')
                    ),
                    name='卖出',
                    hovertemplate='卖出: ¥%{y:.2f}<extra></extra>'
                ),
                row=row, col=col
            )
    
    def _calculate_drawdown(self, equity: np.ndarray) -> np.ndarray:
        """计算回撤序列"""
        running_max = np.maximum.accumulate(equity)
        drawdown = (equity - running_max) / running_max * 100
        return drawdown
