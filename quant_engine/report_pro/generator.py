"""
专业级回测报告生成器

遵循 frontend-design skill 设计理念，采用金融终端风格
"""

import os
import json
from datetime import datetime
from typing import Dict, List, Optional
import pandas as pd
import numpy as np
from loguru import logger

from .metrics import ExtendedMetrics, ExtendedMetricsResult, calculate_rolling_metrics
from .charts import EnhancedCharts, PLOTLY_AVAILABLE
from .stock_info import StockInfoFetcher, StockInfo, format_market_cap, format_number


class ProReportGenerator:
    """
    专业级回测报告生成器
    
    特性：
    - 股票详细信息展示
    - 扩展风险收益指标
    - 多维度可视化图表
    - 金融终端设计风格
    """
    
    def __init__(self, output_dir: str = "reports"):
        """
        Args:
            output_dir: 报告输出目录
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        self.metrics_calculator = ExtendedMetrics()
        self.stock_fetcher = StockInfoFetcher()
        
        if PLOTLY_AVAILABLE:
            self.chart_generator = EnhancedCharts()
        else:
            self.chart_generator = None
            logger.warning("plotly 未安装，部分图表功能将不可用")
    
    def generate(
        self,
        ticker: str,
        formula: str,
        prices_df: pd.DataFrame,
        factor: np.ndarray,
        target_ret: np.ndarray,
        train_split: int,
        sortino: float,
        cost_rate: float = 0.0005,
        stock_name: str = None
    ) -> str:
        """
        生成专业级回测报告
        
        Args:
            ticker: 股票代码
            formula: 因子公式
            prices_df: 价格数据
            factor: 因子值
            target_ret: 目标收益率
            train_split: 训练集分割点
            sortino: Sortino 比率
            cost_rate: 交易成本
            stock_name: 股票名称 (可选)
            
        Returns:
            报告文件路径
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_name = f"{ticker}_{timestamp}_pro"
        report_path = os.path.join(self.output_dir, f"{report_name}.html")
        
        logger.info(f"📊 开始生成专业报告: {ticker}")
        
        # 1. 获取股票信息
        stock_info = self.stock_fetcher.get_info(ticker)
        if stock_name:
            stock_info.name = stock_name
        
        # 补充52周范围和成交额
        stock_info.low_52w, stock_info.high_52w = self.stock_fetcher.get_52w_range(
            ticker, prices_df
        )
        stock_info.avg_volume = self.stock_fetcher.get_avg_turnover(prices_df)
        
        # 2. 计算交易和基础统计
        trades, equity_curve, daily_returns, position = self._calculate_trades(
            prices_df, factor, target_ret, train_split, cost_rate
        )
        
        # 3. 计算买入持有基准
        test_prices = prices_df.iloc[train_split:].copy().reset_index(drop=True)
        benchmark_ret = test_prices['close'].pct_change().fillna(0).values
        benchmark_equity = np.cumprod(1 + benchmark_ret)
        
        # 4. 计算扩展指标
        metrics = self.metrics_calculator.calculate_all(
            daily_returns=daily_returns,
            benchmark_returns=benchmark_ret,
            trades=trades,
            equity_curve=equity_curve
        )
        
        # 5. 计算滚动指标
        rolling = calculate_rolling_metrics(daily_returns, window=30)
        
        # 6. 生成图表
        charts_html = self._generate_charts(
            ticker, prices_df, factor, trades, equity_curve,
            benchmark_equity, train_split, daily_returns, rolling
        )
        
        # 7. 生成HTML
        html = self._create_full_report(
            ticker=ticker,
            stock_info=stock_info,
            formula=formula,
            metrics=metrics,
            charts_html=charts_html,
            trades=trades,
            timestamp=timestamp,
            train_split=train_split,
            total_days=len(prices_df)
        )
        
        # 8. 保存
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html)
        
        logger.success(f"✅ 专业报告已生成: {report_path}")
        
        # 同时保存 JSON
        json_path = os.path.join(self.output_dir, f"{report_name}.json")
        self._save_json(json_path, ticker, stock_info, formula, metrics, trades)
        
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
        test_start = train_split
        f = factor[test_start:]
        ret = target_ret[test_start:]
        prices = prices_df.iloc[test_start:].copy().reset_index(drop=True)
        
        if len(f) == 0:
            return [], np.array([1.0]), np.array([0.0]), np.array([0.0])
        
        min_len = min(len(f), len(ret), len(prices))
        f = f[:min_len]
        ret = ret[:min_len]
        prices = prices[:min_len]
        
        # 信号 -> 仓位
        signal = np.tanh(f)
        raw_pos = (signal > 0).astype(float)
        
        # T+1 规则
        position = raw_pos.copy()
        for i in range(1, len(position)):
            if raw_pos[i-1] > 0 and raw_pos[i] == 0:
                position[i] = raw_pos[i-1]
        
        # 换手
        turnover = np.abs(np.diff(position, prepend=0))
        
        # 日收益
        pnl = position * ret - turnover * cost_rate
        
        # 净值曲线
        equity = np.cumprod(1 + pnl)
        
        # 交易记录
        trades = []
        current_pos = 0
        entry_price = 0
        entry_date = None
        
        for i in range(len(position)):
            new_pos = position[i]
            
            if new_pos != current_pos:
                date = str(prices.iloc[i]['trade_date'])
                price = float(prices.iloc[i]['close'])
                
                if current_pos != 0:
                    pnl_pct = (price - entry_price) / entry_price * 100
                    trades.append({
                        'date': date,
                        'action': 'SELL',
                        'price': price,
                        'pnl_pct': pnl_pct,
                        'entry_date': entry_date,
                        'entry_price': entry_price
                    })
                
                if new_pos != 0:
                    trades.append({
                        'date': date,
                        'action': 'BUY',
                        'price': price,
                        'pnl_pct': 0,
                        'entry_date': None,
                        'entry_price': None
                    })
                    entry_price = price
                    entry_date = date
                
                current_pos = new_pos
        
        return trades, equity, pnl, position
    
    def _generate_charts(
        self,
        ticker: str,
        prices_df: pd.DataFrame,
        factor: np.ndarray,
        trades: List[Dict],
        equity_curve: np.ndarray,
        benchmark_equity: np.ndarray,
        train_split: int,
        daily_returns: np.ndarray,
        rolling: Dict
    ) -> Dict[str, str]:
        """生成所有图表"""
        charts = {}
        
        if not self.chart_generator:
            charts['main'] = "<p style='color: #7d8590;'>请安装 plotly 以查看图表</p>"
            return charts
        
        test_prices = prices_df.iloc[train_split:].copy().reset_index(drop=True)
        dates = test_prices['trade_date']
        
        # 主图表
        charts['main'] = self.chart_generator.create_main_chart(
            ticker, prices_df, factor, trades, equity_curve,
            benchmark_equity, train_split
        )
        
        # 月度热力图
        charts['monthly_heatmap'] = self.chart_generator.create_monthly_heatmap(
            dates, daily_returns
        )
        
        # 收益分布
        charts['return_dist'] = self.chart_generator.create_return_distribution(
            daily_returns
        )
        
        # 滚动夏普
        charts['rolling_sharpe'] = self.chart_generator.create_rolling_sharpe(
            dates, rolling['rolling_sharpe']
        )
        
        # 交易分析
        charts['trade_analysis'] = self.chart_generator.create_trade_analysis_chart(
            trades
        )
        
        return charts
    
    def _create_full_report(
        self,
        ticker: str,
        stock_info: StockInfo,
        formula: str,
        metrics: ExtendedMetricsResult,
        charts_html: Dict[str, str],
        trades: List[Dict],
        timestamp: str,
        train_split: int,
        total_days: int
    ) -> str:
        """生成完整HTML报告"""
        
        # 股票信息卡片
        stock_info_html = self._create_stock_info_card(stock_info)
        
        # 指标卡片
        metrics_html = self._create_metrics_cards(metrics, train_split, total_days)
        
        # 交易明细表
        trades_html = self._create_trades_table(trades)
        
        return f'''
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AlphaGPT Pro 回测报告 - {ticker} {stock_info.name}</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700&family=JetBrains+Mono:wght@400;500&family=Noto+Sans+SC:wght@400;500;700&display=swap" rel="stylesheet">
    <style>
        {self._get_css_styles()}
    </style>
</head>
<body>
    <div class="container">
        <!-- 头部 -->
        <header class="header">
            <div class="header-left">
                <h1 class="title">
                    <span class="logo">⚡</span> AlphaGPT Pro
                </h1>
                <p class="subtitle">量化策略回测分析报告</p>
            </div>
            <div class="header-right">
                <div class="ticker-badge">
                    <span class="ticker-code">{ticker}</span>
                    <span class="ticker-name">{stock_info.name}</span>
                </div>
                <div class="timestamp">生成时间: {timestamp}</div>
            </div>
        </header>
        
        <!-- 股票信息 -->
        <section class="section">
            <h2 class="section-title">📋 标的信息</h2>
            {stock_info_html}
        </section>
        
        <!-- 因子公式 -->
        <section class="section">
            <h2 class="section-title">🧮 交易因子</h2>
            <div class="formula-card">
                <code class="formula">{formula}</code>
            </div>
        </section>
        
        <!-- 核心指标 -->
        <section class="section">
            <h2 class="section-title">📊 核心指标</h2>
            {metrics_html}
        </section>
        
        <!-- 主图表 -->
        <section class="section">
            <h2 class="section-title">📈 策略走势</h2>
            <div class="chart-container main-chart">
                {charts_html.get('main', '')}
            </div>
        </section>
        
        <!-- 辅助图表 -->
        <section class="section">
            <h2 class="section-title">📉 深度分析</h2>
            <div class="charts-grid">
                <div class="chart-card">
                    <h4>月度收益热力图</h4>
                    {charts_html.get('monthly_heatmap', '')}
                </div>
                <div class="chart-card">
                    <h4>日收益分布</h4>
                    {charts_html.get('return_dist', '')}
                </div>
                <div class="chart-card">
                    <h4>滚动夏普比率 (30日)</h4>
                    {charts_html.get('rolling_sharpe', '')}
                </div>
                <div class="chart-card">
                    <h4>逐笔交易收益</h4>
                    {charts_html.get('trade_analysis', '')}
                </div>
            </div>
        </section>
        
        <!-- 交易明细 -->
        <section class="section">
            <h2 class="section-title">📋 交易明细</h2>
            {trades_html}
        </section>
        
        <!-- 页脚 -->
        <footer class="footer">
            <p>由 <strong>AlphaGPT</strong> 自动生成 | Transformer + 强化学习因子挖掘系统</p>
            <p class="disclaimer">本报告仅供研究参考，不构成任何投资建议</p>
        </footer>
    </div>
</body>
</html>
'''
    
    def _create_stock_info_card(self, info: StockInfo) -> str:
        """创建股票信息卡片"""
        return f'''
        <div class="stock-info-grid">
            <div class="info-item">
                <span class="info-label">股票代码</span>
                <span class="info-value primary">{info.code}</span>
            </div>
            <div class="info-item">
                <span class="info-label">股票名称</span>
                <span class="info-value">{info.name}</span>
            </div>
            <div class="info-item">
                <span class="info-label">所属行业</span>
                <span class="info-value">{info.industry}</span>
            </div>
            <div class="info-item">
                <span class="info-label">总市值</span>
                <span class="info-value">{format_market_cap(info.market_cap)}</span>
            </div>
            <div class="info-item">
                <span class="info-label">流通市值</span>
                <span class="info-value">{format_market_cap(info.circulating_cap)}</span>
            </div>
            <div class="info-item">
                <span class="info-label">市盈率 (PE)</span>
                <span class="info-value">{format_number(info.pe_ratio)}</span>
            </div>
            <div class="info-item">
                <span class="info-label">市净率 (PB)</span>
                <span class="info-value">{format_number(info.pb_ratio)}</span>
            </div>
            <div class="info-item">
                <span class="info-label">52周范围</span>
                <span class="info-value">{info.low_52w:.2f} - {info.high_52w:.2f}</span>
            </div>
            <div class="info-item">
                <span class="info-label">日均成交</span>
                <span class="info-value">{info.avg_volume:.2f} 亿</span>
            </div>
            <div class="info-item">
                <span class="info-label">上市日期</span>
                <span class="info-value">{info.listing_date}</span>
            </div>
        </div>
        '''
    
    def _create_metrics_cards(
        self, 
        m: ExtendedMetricsResult,
        train_split: int,
        total_days: int
    ) -> str:
        """创建指标卡片"""
        ret_color = 'profit' if m.total_return > 0 else 'loss'
        excess_color = 'profit' if m.excess_return > 0 else 'loss'
        
        return f'''
        <div class="metrics-grid">
            <!-- 收益指标 -->
            <div class="metric-card">
                <h4>📈 收益指标</h4>
                <div class="metric-row">
                    <span class="metric-label">累计收益</span>
                    <span class="metric-value {ret_color}">{m.total_return:+.2f}%</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">年化收益</span>
                    <span class="metric-value">{m.annual_return:+.2f}%</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">基准收益</span>
                    <span class="metric-value muted">{m.benchmark_return:+.2f}%</span>
                </div>
                <div class="metric-row highlight">
                    <span class="metric-label">超额收益 (α)</span>
                    <span class="metric-value {excess_color}">{m.excess_return:+.2f}%</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">Beta (β)</span>
                    <span class="metric-value">{m.beta:.2f}</span>
                </div>
            </div>
            
            <!-- 风险调整收益 -->
            <div class="metric-card">
                <h4>⚖️ 风险调整收益</h4>
                <div class="metric-row">
                    <span class="metric-label">Sharpe 比率</span>
                    <span class="metric-value">{m.sharpe_ratio:.2f}</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">Sortino 比率</span>
                    <span class="metric-value">{m.sortino_ratio:.2f}</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">Calmar 比率</span>
                    <span class="metric-value">{m.calmar_ratio:.2f}</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">信息比率 (IR)</span>
                    <span class="metric-value">{m.information_ratio:.2f}</span>
                </div>
            </div>
            
            <!-- 风险指标 -->
            <div class="metric-card">
                <h4>⚠️ 风险指标</h4>
                <div class="metric-row">
                    <span class="metric-label">年化波动率</span>
                    <span class="metric-value">{m.volatility:.2f}%</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">下行波动率</span>
                    <span class="metric-value">{m.downside_volatility:.2f}%</span>
                </div>
                <div class="metric-row highlight">
                    <span class="metric-label">最大回撤</span>
                    <span class="metric-value loss">-{m.max_drawdown:.2f}%</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">VaR (95%)</span>
                    <span class="metric-value">-{m.var_95:.2f}%</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">CVaR (ES)</span>
                    <span class="metric-value">-{m.cvar_95:.2f}%</span>
                </div>
            </div>
            
            <!-- 交易统计 -->
            <div class="metric-card">
                <h4>🔄 交易统计</h4>
                <div class="metric-row">
                    <span class="metric-label">总交易次数</span>
                    <span class="metric-value">{m.total_trades}</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">胜率</span>
                    <span class="metric-value">{m.win_rate:.1f}%</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">盈亏比</span>
                    <span class="metric-value">{m.profit_factor:.2f}</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">平均持仓天数</span>
                    <span class="metric-value">{m.avg_holding_days:.1f}</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">最大连续盈利</span>
                    <span class="metric-value profit">{m.max_consecutive_wins}</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">最大连续亏损</span>
                    <span class="metric-value loss">{m.max_consecutive_losses}</span>
                </div>
            </div>
            
            <!-- 单笔交易 -->
            <div class="metric-card">
                <h4>💰 极值交易</h4>
                <div class="metric-row">
                    <span class="metric-label">最大单笔盈利</span>
                    <span class="metric-value profit">{m.max_win:+.2f}%</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">最大单笔亏损</span>
                    <span class="metric-value loss">{m.max_loss:+.2f}%</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">平均盈利</span>
                    <span class="metric-value profit">{m.avg_win:+.2f}%</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">平均亏损</span>
                    <span class="metric-value loss">{m.avg_loss:+.2f}%</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">最长持仓</span>
                    <span class="metric-value">{m.max_holding_days} 天</span>
                </div>
            </div>
            
            <!-- 数据统计 -->
            <div class="metric-card">
                <h4>📅 数据范围</h4>
                <div class="metric-row">
                    <span class="metric-label">训练集天数</span>
                    <span class="metric-value">{train_split}</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">测试集天数</span>
                    <span class="metric-value">{total_days - train_split}</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">回撤持续天数</span>
                    <span class="metric-value">{m.max_drawdown_duration}</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">恢复天数</span>
                    <span class="metric-value">{m.recovery_days}</span>
                </div>
            </div>
        </div>
        '''
    
    def _create_trades_table(self, trades: List[Dict]) -> str:
        """创建交易明细表"""
        if not trades:
            return "<p class='no-data'>暂无交易记录</p>"
        
        rows = []
        for i, t in enumerate(trades, 1):
            action_class = 'buy' if t['action'] == 'BUY' else 'sell'
            pnl = t.get('pnl_pct', 0)
            
            if pnl > 0:
                pnl_class = 'profit'
                pnl_str = f"+{pnl:.2f}%"
            elif pnl < 0:
                pnl_class = 'loss'
                pnl_str = f"{pnl:.2f}%"
            else:
                pnl_class = 'muted'
                pnl_str = "--"
            
            rows.append(f'''
                <tr>
                    <td>{i}</td>
                    <td>{t['date']}</td>
                    <td class="action-{action_class}">{t['action']}</td>
                    <td>¥{t['price']:.2f}</td>
                    <td class="{pnl_class}">{pnl_str}</td>
                </tr>
            ''')
        
        return f'''
        <div class="table-container">
            <table class="trades-table">
                <thead>
                    <tr>
                        <th>#</th>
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
        </div>
        '''
    
    def _get_css_styles(self) -> str:
        """获取CSS样式"""
        return '''
        :root {
            --bg-primary: #0d1117;
            --bg-secondary: #161b22;
            --bg-card: #1c2128;
            --accent-cyan: #00d4ff;
            --accent-gold: #f0b90b;
            --profit: #00c853;
            --loss: #ff5252;
            --text-primary: #e6edf3;
            --text-muted: #7d8590;
            --border: #30363d;
            --border-light: #3d444d;
        }
        
        * { margin: 0; padding: 0; box-sizing: border-box; }
        
        body {
            font-family: 'Noto Sans SC', 'Microsoft YaHei', sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            line-height: 1.6;
            min-height: 100vh;
        }
        
        .container {
            max-width: 1600px;
            margin: 0 auto;
            padding: 20px;
        }
        
        /* 头部 */
        .header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 30px 0;
            border-bottom: 1px solid var(--border);
            margin-bottom: 30px;
        }
        
        .title {
            font-family: 'Orbitron', sans-serif;
            font-size: 2em;
            color: var(--accent-cyan);
            display: flex;
            align-items: center;
            gap: 10px;
        }
        
        .logo {
            font-size: 1.2em;
        }
        
        .subtitle {
            color: var(--text-muted);
            font-size: 0.9em;
            margin-top: 5px;
        }
        
        .ticker-badge {
            background: linear-gradient(135deg, var(--accent-cyan), #0099cc);
            padding: 10px 20px;
            border-radius: 8px;
            text-align: center;
        }
        
        .ticker-code {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.5em;
            font-weight: bold;
            display: block;
        }
        
        .ticker-name {
            font-size: 0.9em;
            opacity: 0.9;
        }
        
        .timestamp {
            color: var(--text-muted);
            font-size: 0.85em;
            margin-top: 10px;
            text-align: right;
        }
        
        /* 区块 */
        .section {
            margin-bottom: 40px;
        }
        
        .section-title {
            font-size: 1.3em;
            color: var(--accent-cyan);
            margin-bottom: 20px;
            padding-bottom: 10px;
            border-bottom: 2px solid var(--border);
        }
        
        /* 股票信息网格 */
        .stock-info-grid {
            display: grid;
            grid-template-columns: repeat(5, 1fr);
            gap: 15px;
        }
        
        .info-item {
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 15px;
            text-align: center;
        }
        
        .info-label {
            display: block;
            font-size: 0.8em;
            color: var(--text-muted);
            margin-bottom: 5px;
        }
        
        .info-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.1em;
            font-weight: 500;
        }
        
        .info-value.primary {
            color: var(--accent-cyan);
            font-size: 1.3em;
        }
        
        /* 公式卡片 */
        .formula-card {
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 20px;
        }
        
        .formula {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1em;
            color: var(--accent-gold);
            word-break: break-all;
            display: block;
        }
        
        /* 指标网格 */
        .metrics-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 20px;
        }
        
        .metric-card {
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 20px;
        }
        
        .metric-card h4 {
            color: var(--accent-cyan);
            margin-bottom: 15px;
            font-size: 1em;
        }
        
        .metric-row {
            display: flex;
            justify-content: space-between;
            padding: 8px 0;
            border-bottom: 1px solid var(--border);
        }
        
        .metric-row:last-child {
            border-bottom: none;
        }
        
        .metric-row.highlight {
            background: rgba(0, 212, 255, 0.05);
            margin: 0 -20px;
            padding: 8px 20px;
        }
        
        .metric-label {
            color: var(--text-muted);
            font-size: 0.9em;
        }
        
        .metric-value {
            font-family: 'JetBrains Mono', monospace;
            font-weight: 500;
        }
        
        .metric-value.profit { color: var(--profit); }
        .metric-value.loss { color: var(--loss); }
        .metric-value.muted { color: var(--text-muted); }
        
        /* 图表 */
        .chart-container {
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 15px;
            overflow: hidden;
        }
        
        .main-chart {
            min-height: 1000px;
        }
        
        .charts-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 20px;
        }
        
        .chart-card {
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 15px;
        }
        
        .chart-card h4 {
            color: var(--text-primary);
            font-size: 0.95em;
            margin-bottom: 10px;
        }
        
        /* 交易表格 */
        .table-container {
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 12px;
            overflow: hidden;
            max-height: 500px;
            overflow-y: auto;
        }
        
        .trades-table {
            width: 100%;
            border-collapse: collapse;
        }
        
        .trades-table th,
        .trades-table td {
            padding: 12px 15px;
            text-align: left;
            border-bottom: 1px solid var(--border);
        }
        
        .trades-table th {
            background: var(--bg-secondary);
            color: var(--accent-cyan);
            font-weight: 500;
            position: sticky;
            top: 0;
        }
        
        .trades-table tr:hover {
            background: rgba(0, 212, 255, 0.05);
        }
        
        .action-buy { color: var(--loss); font-weight: bold; }
        .action-sell { color: var(--profit); font-weight: bold; }
        
        .profit { color: var(--profit); }
        .loss { color: var(--loss); }
        .muted { color: var(--text-muted); }
        
        /* 页脚 */
        .footer {
            text-align: center;
            padding: 30px 0;
            margin-top: 50px;
            border-top: 1px solid var(--border);
            color: var(--text-muted);
        }
        
        .footer strong {
            color: var(--accent-cyan);
        }
        
        .disclaimer {
            font-size: 0.8em;
            margin-top: 10px;
            color: var(--text-muted);
            opacity: 0.7;
        }
        
        .no-data {
            text-align: center;
            color: var(--text-muted);
            padding: 40px;
        }
        
        /* 响应式 */
        @media (max-width: 1200px) {
            .metrics-grid { grid-template-columns: repeat(2, 1fr); }
            .stock-info-grid { grid-template-columns: repeat(3, 1fr); }
        }
        
        @media (max-width: 768px) {
            .header { flex-direction: column; gap: 20px; text-align: center; }
            .metrics-grid { grid-template-columns: 1fr; }
            .stock-info-grid { grid-template-columns: repeat(2, 1fr); }
            .charts-grid { grid-template-columns: 1fr; }
            .timestamp { text-align: center; }
        }
        '''
    
    def _save_json(
        self,
        path: str,
        ticker: str,
        stock_info: StockInfo,
        formula: str,
        metrics: ExtendedMetricsResult,
        trades: List[Dict]
    ):
        """保存JSON数据"""
        data = {
            'ticker': ticker,
            'stock_info': {
                'name': stock_info.name,
                'industry': stock_info.industry,
                'market_cap': stock_info.market_cap,
                'pe_ratio': stock_info.pe_ratio,
                'pb_ratio': stock_info.pb_ratio
            },
            'formula': formula,
            'metrics': {
                'total_return': metrics.total_return,
                'annual_return': metrics.annual_return,
                'sharpe_ratio': metrics.sharpe_ratio,
                'sortino_ratio': metrics.sortino_ratio,
                'max_drawdown': metrics.max_drawdown,
                'win_rate': metrics.win_rate,
                'total_trades': metrics.total_trades
            },
            'trades': trades,
            'generated_at': datetime.now().isoformat()
        }
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)
