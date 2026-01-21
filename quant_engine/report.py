"""
回测报告生成器

生成包含 K 线图、买卖信号、交易明细的 HTML 报告
"""
import os
import json
from datetime import datetime
from typing import Dict, List, Optional
import pandas as pd
import numpy as np
from loguru import logger

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    logger.warning("plotly 未安装，将使用简单图表")


class ReportGenerator:
    """
    回测报告生成器
    
    生成包含以下内容的 HTML 报告：
    - K 线图 + 净值曲线叠加
    - 买卖信号标记 (B/S)
    - 每笔交易明细
    - 完整统计指标
    """
    
    def __init__(self, output_dir: str = "reports"):
        """
        Args:
            output_dir: 报告输出目录
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
    def generate(
        self,
        ticker: str,
        formula: str,
        prices_df: pd.DataFrame,
        factor: np.ndarray,
        target_ret: np.ndarray,
        train_split: int,
        sortino: float,
        cost_rate: float = 0.0005
    ) -> str:
        """
        生成完整的回测报告
        
        Args:
            ticker: 股票代码
            formula: 因子公式
            prices_df: 价格数据
            factor: 因子值
            target_ret: 目标收益率
            train_split: 训练集分割点
            sortino: Sortino 比率
            cost_rate: 交易成本
            
        Returns:
            报告文件路径
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_name = f"{ticker}_{timestamp}"
        report_path = os.path.join(self.output_dir, f"{report_name}.html")
        
        # 1. 计算交易信号和收益
        trades, equity_curve, stats = self._calculate_trades(
            prices_df, factor, target_ret, train_split, cost_rate
        )
        
        # 2. 生成图表
        if PLOTLY_AVAILABLE:
            chart_html = self._create_plotly_chart(
                ticker, prices_df, factor, trades, equity_curve, train_split
            )
        else:
            chart_html = "<p>请安装 plotly 以查看交互式图表: pip install plotly</p>"
        
        # 3. 生成交易明细表
        trades_html = self._create_trades_table(trades)
        
        # 4. 生成统计摘要
        summary_html = self._create_summary(ticker, formula, sortino, stats, train_split, len(prices_df))
        
        # 5. 组装完整报告
        html = self._create_full_report(
            ticker, formula, chart_html, trades_html, summary_html, timestamp
        )
        
        # 6. 保存
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html)
            
        logger.success(f"📊 报告已生成: {report_path}")
        
        # 同时保存 JSON 数据
        json_path = os.path.join(self.output_dir, f"{report_name}.json")
        self._save_json(json_path, ticker, formula, sortino, stats, trades)
        
        return report_path
    
    def _calculate_trades(
        self,
        prices_df: pd.DataFrame,
        factor: np.ndarray,
        target_ret: np.ndarray,
        train_split: int,
        cost_rate: float
    ) -> tuple:
        """计算交易信号和收益"""
        # 使用测试集
        test_start = train_split
        f = factor[test_start:]
        ret = target_ret[test_start:]
        prices = prices_df.iloc[test_start:].copy()
        prices = prices.reset_index(drop=True)

        if len(f) == 0:
            logger.warning("测试集因子为空，跳过报告生成")
            empty_stats = {
                'total_return': 0.0, 'max_drawdown': 0.0, 'win_rate': 0.0,
                'total_trades': 0, 'win_trades': 0, 'avg_pnl': 0.0,
                'volatility': 0.0, 'sharpe': 0.0
            }
            return [], np.array([1.0]), empty_stats

        # 确保数据长度一致
        min_len = min(len(f), len(ret), len(prices))
        f = f[:min_len]
        ret = ret[:min_len]
        prices = prices[:min_len]
        
        # 信号 -> 仓位 (A股规则: 只做多 0/1)
        signal = np.tanh(f)
        raw_pos = (signal > 0).astype(float)
        
        # T+1 规则: 持仓后次日才能卖出
        position = raw_pos.copy()
        for i in range(1, len(position)):
            if raw_pos[i-1] > 0 and raw_pos[i] == 0:
                position[i] = raw_pos[i-1]  # T+1 延迟卖出
        
        # 计算换手
        turnover = np.abs(np.diff(position, prepend=0))
        
        # 日收益
        pnl = position * ret - turnover * cost_rate
        
        # 净值曲线
        equity = np.cumprod(1 + pnl)
        
        # 找出交易点
        trades = []
        current_pos = 0
        entry_price = 0
        entry_date = None
        
        for i in range(len(position)):
            new_pos = position[i]
            
            if new_pos != current_pos:
                # 有交易发生
                date = str(prices.iloc[i]['trade_date'])
                price = float(prices.iloc[i]['close'])
                
                if current_pos != 0:
                    # 平仓 (A股只有卖出，无 COVER)
                    pnl_pct = (price - entry_price) / entry_price * 100
                    trades.append({
                        'date': date,
                        'action': 'SELL',
                        'price': price,
                        'position': 0,
                        'pnl_pct': pnl_pct,
                        'entry_date': entry_date,
                        'entry_price': entry_price
                    })
                
                if new_pos != 0:
                    # 开仓 (A股只有买入，无 SHORT)
                    trades.append({
                        'date': date,
                        'action': 'BUY',
                        'price': price,
                        'position': 1,
                        'pnl_pct': 0,
                        'entry_date': None,
                        'entry_price': None
                    })
                    entry_price = price
                    entry_date = date
                
                current_pos = new_pos
        
        # 统计
        total_ret = (equity[-1] - 1) * 100
        max_dd = np.max(1 - equity / np.maximum.accumulate(equity)) * 100
        win_trades = sum(1 for t in trades if t['pnl_pct'] > 0)
        total_trades = sum(1 for t in trades if t['action'] == 'SELL')
        
        stats = {
            'total_return': total_ret,
            'max_drawdown': max_dd,
            'win_rate': win_trades / max(total_trades, 1) * 100,
            'total_trades': total_trades,
            'win_trades': win_trades,
            'avg_pnl': np.mean([t['pnl_pct'] for t in trades if t['pnl_pct'] != 0]) if trades else 0,
            'volatility': np.std(pnl) * np.sqrt(252) * 100,
            'sharpe': (np.mean(pnl) - 0.02/252) / (np.std(pnl) + 1e-6) * np.sqrt(252)
        }
        
        return trades, equity, stats
    
    def _create_plotly_chart(
        self,
        ticker: str,
        prices_df: pd.DataFrame,
        factor: np.ndarray,
        trades: List[Dict],
        equity_curve: np.ndarray,
        train_split: int
    ) -> str:
        """创建 Plotly 交互式图表"""
        test_prices = prices_df.iloc[train_split:].copy()
        test_prices = test_prices.reset_index(drop=True)
        
        # 创建子图
        fig = make_subplots(
            rows=3, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            row_heights=[0.5, 0.25, 0.25],
            subplot_titles=['K线图 + 买卖点', '净值曲线', '因子值']
        )
        
        dates = pd.to_datetime(test_prices['trade_date'], format='%Y%m%d')
        
        # 1. K 线图
        fig.add_trace(
            go.Candlestick(
                x=dates,
                open=test_prices['open'],
                high=test_prices['high'],
                low=test_prices['low'],
                close=test_prices['close'],
                name='K线',
                increasing_line_color='red',
                decreasing_line_color='green'
            ),
            row=1, col=1
        )
        
        # 买卖点标记
        buy_dates = []
        buy_prices = []
        sell_dates = []
        sell_prices = []
        
        for trade in trades:
            trade_date = pd.to_datetime(trade['date'], format='%Y%m%d')
            if trade['action'] in ['BUY']:
                buy_dates.append(trade_date)
                buy_prices.append(trade['price'])
            elif trade['action'] in ['SELL']:
                sell_dates.append(trade_date)
                sell_prices.append(trade['price'])
        
        if buy_dates:
            fig.add_trace(
                go.Scatter(
                    x=buy_dates,
                    y=buy_prices,
                    mode='markers',
                    marker=dict(symbol='triangle-up', size=15, color='red'),
                    name='买入 (B)',
                    text=['B'] * len(buy_dates),
                    textposition='top center'
                ),
                row=1, col=1
            )
        
        if sell_dates:
            fig.add_trace(
                go.Scatter(
                    x=sell_dates,
                    y=sell_prices,
                    mode='markers',
                    marker=dict(symbol='triangle-down', size=15, color='green'),
                    name='卖出 (S)',
                    text=['S'] * len(sell_dates),
                    textposition='bottom center'
                ),
                row=1, col=1
            )
        
        # 2. 净值曲线
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=equity_curve,
                mode='lines',
                name='策略净值',
                line=dict(color='blue', width=2)
            ),
            row=2, col=1
        )
        
        # 基准线
        fig.add_hline(y=1.0, line_dash="dash", line_color="gray", row=2, col=1)
        
        # 3. 因子值
        test_factor = factor[train_split:]
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=test_factor,
                mode='lines',
                name='因子值',
                line=dict(color='purple', width=1)
            ),
            row=3, col=1
        )
        
        fig.add_hline(y=0, line_dash="dash", line_color="gray", row=3, col=1)
        
        # 布局
        fig.update_layout(
            title=f'{ticker} 回测报告',
            height=900,
            showlegend=True,
            xaxis_rangeslider_visible=False,
            template='plotly_white',
            font=dict(family="Microsoft YaHei, Arial", size=12)
        )
        
        fig.update_yaxes(title_text="价格", row=1, col=1)
        fig.update_yaxes(title_text="净值", row=2, col=1)
        fig.update_yaxes(title_text="因子", row=3, col=1)
        fig.update_xaxes(title_text="日期", row=3, col=1)
        
        return fig.to_html(full_html=False, include_plotlyjs='cdn')
    
    def _create_trades_table(self, trades: List[Dict]) -> str:
        """创建交易明细表"""
        if not trades:
            return "<p>无交易记录</p>"
        
        rows = []
        for t in trades:
            pnl_color = 'green' if t['pnl_pct'] > 0 else ('red' if t['pnl_pct'] < 0 else 'gray')
            pnl_str = f"{t['pnl_pct']:+.2f}%" if t['pnl_pct'] != 0 else "-"
            
            rows.append(f"""
            <tr>
                <td>{t['date']}</td>
                <td class="action-{t['action'].lower()}">{t['action']}</td>
                <td>{t['price']:.2f}</td>
                <td style="color: {pnl_color}; font-weight: bold;">{pnl_str}</td>
            </tr>
            """)
        
        return f"""
        <table class="trades-table">
            <thead>
                <tr>
                    <th>日期</th>
                    <th>操作</th>
                    <th>价格</th>
                    <th>收益</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows)}
            </tbody>
        </table>
        """
    
    def _create_summary(
        self,
        ticker: str,
        formula: str,
        sortino: float,
        stats: Dict,
        train_split: int,
        total_days: int
    ) -> str:
        """创建统计摘要"""
        ret_color = 'green' if stats['total_return'] > 0 else 'red'
        
        return f"""
        <div class="summary-grid">
            <div class="summary-card">
                <h4>📈 收益指标</h4>
                <div class="stat">
                    <span class="label">测试集收益</span>
                    <span class="value" style="color: {ret_color}">{stats['total_return']:.2f}%</span>
                </div>
                <div class="stat">
                    <span class="label">年化波动率</span>
                    <span class="value">{stats['volatility']:.2f}%</span>
                </div>
                <div class="stat">
                    <span class="label">Sharpe 比率</span>
                    <span class="value">{stats['sharpe']:.2f}</span>
                </div>
                <div class="stat">
                    <span class="label">Sortino 比率</span>
                    <span class="value">{sortino:.2f}</span>
                </div>
            </div>
            
            <div class="summary-card">
                <h4>📉 风险指标</h4>
                <div class="stat">
                    <span class="label">最大回撤</span>
                    <span class="value" style="color: red">{stats['max_drawdown']:.2f}%</span>
                </div>
                <div class="stat">
                    <span class="label">胜率</span>
                    <span class="value">{stats['win_rate']:.1f}%</span>
                </div>
                <div class="stat">
                    <span class="label">平均每笔收益</span>
                    <span class="value">{stats['avg_pnl']:.2f}%</span>
                </div>
            </div>
            
            <div class="summary-card">
                <h4>📊 交易统计</h4>
                <div class="stat">
                    <span class="label">总交易次数</span>
                    <span class="value">{stats['total_trades']}</span>
                </div>
                <div class="stat">
                    <span class="label">盈利次数</span>
                    <span class="value">{stats['win_trades']}</span>
                </div>
                <div class="stat">
                    <span class="label">训练集天数</span>
                    <span class="value">{train_split}</span>
                </div>
                <div class="stat">
                    <span class="label">测试集天数</span>
                    <span class="value">{total_days - train_split}</span>
                </div>
            </div>
            
            <div class="summary-card full-width">
                <h4>🧮 因子公式</h4>
                <code class="formula">{formula}</code>
            </div>
        </div>
        """
    
    def _create_full_report(
        self,
        ticker: str,
        formula: str,
        chart_html: str,
        trades_html: str,
        summary_html: str,
        timestamp: str
    ) -> str:
        """组装完整 HTML 报告"""
        return f"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AlphaGPT 回测报告 - {ticker}</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: "Microsoft YaHei", "PingFang SC", Arial, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            color: #eee;
            min-height: 100vh;
            padding: 20px;
        }}
        .container {{ max-width: 1400px; margin: 0 auto; }}
        
        header {{
            text-align: center;
            padding: 30px 0;
            border-bottom: 1px solid #333;
            margin-bottom: 30px;
        }}
        header h1 {{ font-size: 2.5em; color: #00d4ff; }}
        header .meta {{ color: #888; margin-top: 10px; }}
        
        .chart-container {{
            background: #fff;
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 30px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.3);
        }}
        
        .summary-grid {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 20px;
            margin-bottom: 30px;
        }}
        
        .summary-card {{
            background: rgba(255,255,255,0.05);
            border: 1px solid #333;
            border-radius: 12px;
            padding: 20px;
        }}
        .summary-card.full-width {{ grid-column: span 3; }}
        .summary-card h4 {{ color: #00d4ff; margin-bottom: 15px; }}
        
        .stat {{
            display: flex;
            justify-content: space-between;
            padding: 8px 0;
            border-bottom: 1px solid #333;
        }}
        .stat:last-child {{ border-bottom: none; }}
        .stat .label {{ color: #888; }}
        .stat .value {{ font-weight: bold; font-size: 1.1em; }}
        
        .formula {{
            display: block;
            background: #0a0a1a;
            padding: 15px;
            border-radius: 8px;
            font-family: Consolas, monospace;
            color: #00ff88;
            font-size: 1.2em;
            word-break: break-all;
        }}
        
        .trades-section {{ margin-top: 30px; }}
        .trades-section h3 {{ color: #00d4ff; margin-bottom: 15px; }}
        
        .trades-table {{
            width: 100%;
            border-collapse: collapse;
            background: rgba(255,255,255,0.05);
            border-radius: 8px;
            overflow: hidden;
        }}
        .trades-table th, .trades-table td {{
            padding: 12px 15px;
            text-align: left;
            border-bottom: 1px solid #333;
        }}
        .trades-table th {{ background: #00d4ff; color: #000; }}
        .trades-table tr:hover {{ background: rgba(0,212,255,0.1); }}
        
        .action-buy {{ color: #ff4444; font-weight: bold; }}
        .action-sell {{ color: #44ff44; font-weight: bold; }}
        .action-short {{ color: #ff8844; font-weight: bold; }}
        .action-cover {{ color: #44ff88; font-weight: bold; }}
        
        footer {{
            text-align: center;
            padding: 30px 0;
            margin-top: 50px;
            border-top: 1px solid #333;
            color: #666;
        }}
        
        @media (max-width: 768px) {{
            .summary-grid {{ grid-template-columns: 1fr; }}
            .summary-card.full-width {{ grid-column: span 1; }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>📊 AlphaGPT 回测报告</h1>
            <div class="meta">
                股票代码: <strong>{ticker}</strong> | 
                生成时间: {timestamp}
            </div>
        </header>
        
        <section>
            {summary_html}
        </section>
        
        <section class="chart-container">
            {chart_html}
        </section>
        
        <section class="trades-section">
            <h3>📋 交易明细</h3>
            {trades_html}
        </section>
        
        <footer>
            <p>由 AlphaGPT 自动生成 | Transformer + 强化学习因子挖掘系统</p>
        </footer>
    </div>
</body>
</html>
        """
    
    def _save_json(
        self,
        path: str,
        ticker: str,
        formula: str,
        sortino: float,
        stats: Dict,
        trades: List[Dict]
    ):
        """保存 JSON 数据"""
        data = {
            'ticker': ticker,
            'formula': formula,
            'sortino': sortino,
            'stats': stats,
            'trades': trades,
            'generated_at': datetime.now().isoformat()
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)
