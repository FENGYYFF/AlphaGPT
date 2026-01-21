"""
多因子组合交易系统

用法:
    python -m quant_engine.multi_factor_trader --ticker 600519
"""
import argparse
import numpy as np
import pandas as pd
import torch
import webbrowser
from datetime import datetime
from typing import Dict, List
from loguru import logger

from .factor_pool import FactorPool
from .factor_optimizer import FactorOptimizer
from .rolling_optimizer import RollingFactorOptimizer
from .lgbm_combiner import LGBMFactorCombiner
from .backtest_vectorized import sim
from .config import config
from .report import ReportGenerator
from .report_pro import ProReportGenerator
from .model_persistence import ModelPersister
from . import data


class MultiFactorTrader:
    """
    多因子组合交易系统
    
    三阶段流程：
    1. 构建因子池（挖掘 N 个低相关因子）
    2. 优化因子权重
    3. 仓位管理与模拟交易
    """
    
    def __init__(
        self,
        ticker: str,
        initial_capital: float = 100000,
        pool_size: int = 10,
        factor_iterations: int = 50,
        weight_iterations: int = 1000,
        test_days: int = 252,
        use_rolling: bool = False,
        rolling_lookback: int = 252,
        rolling_rebalance: int = 20,
        use_lgbm: bool = False,
        save_path: str = None,
        load_path: str = None,
        predict_mode: bool = False,
        use_pro_report: bool = True  # 默认使用专业报告
    ):
        """
        Args:
            ticker: 股票代码
            initial_capital: 初始资金
            pool_size: 因子池大小
            factor_iterations: 每个因子训练迭代次数
            weight_iterations: 权重优化迭代次数
            test_days: 测试期天数
            use_rolling: 是否使用滚动/动态权重
            rolling_lookback: 滚动窗口长度
            rolling_rebalance: 调仓周期
            use_lgbm: 是否使用 LightGBM 模型
            save_path: 模型保存路径
            load_path: 模型加载路径
            predict_mode: 是否仅预测下一日信号
            use_pro_report: 是否使用专业级报告
        """
        self.ticker = ticker
        self.initial_capital = initial_capital
        self.pool_size = pool_size
        self.factor_iterations = factor_iterations
        self.weight_iterations = weight_iterations
        self.test_days = test_days
        self.use_rolling = use_rolling
        self.rolling_lookback = rolling_lookback
        self.rolling_rebalance = rolling_rebalance
        self.use_lgbm = use_lgbm
        self.save_path = save_path
        self.load_path = load_path
        self.predict_mode = predict_mode
        self.use_pro_report = use_pro_report
        
        # 组件
        self.factor_pool = None
        self.optimizer = FactorOptimizer(iterations=weight_iterations)
        self.rolling_optimizer = RollingFactorOptimizer(
            lookback=rolling_lookback,
            rebalance_period=rolling_rebalance,
            iterations=max(100, weight_iterations // 5) # Faster iterations for rolling
        ) if use_rolling else None
        
        self.lgbm_combiner = LGBMFactorCombiner() if use_lgbm else None
        self.report_gen = ProReportGenerator() if use_pro_report else ReportGenerator()
        self.persister = ModelPersister()
        
        # 结果
        self.factors = []
        self.weights = None
        self.combined_signal = None
        self.equity_curve = []
        
    def run(self) -> Dict:
        """运行完整流程"""
        logger.info("=" * 60)
        logger.info(f"🚀 多因子组合交易系统")
        logger.info(f"   股票: {self.ticker}")
        logger.info(f"   本金: {self.initial_capital:,.0f} 元")
        logger.info(f"   因子池: {self.pool_size} 个因子")
        logger.info("=" * 60)
        
        # ========== Phase 1: 构建因子池 ==========
        if self.load_path:
            logger.info(f"\n� Loading Model from: {self.load_path}")
            model_data = self.persister.load(self.load_path)
            
            # 恢复因子池
            self.factor_pool = FactorPool(ticker=self.ticker, pool_size=len(model_data['factors']))
            self.factor_pool.miner = self.factor_pool._init_miner() # Initialize miner for data loading
            self.factor_pool.miner.prepare_data() # Load data
            
            # Reconstruct factors
            from .factor_pool import Factor
            self.factors = []
            for f_data in model_data['factors']:
                tokens = f_data['tokens']
                # Execute formula to get values
                values = self.factor_pool.miner.execute_formula(tokens)
                if values is None:
                    logger.warning(f"Failed to execute formula: {f_data['formula']}")
                    continue
                self.factors.append(Factor(
                    tokens=tokens, 
                    formula=f_data['formula'], 
                    values=values, 
                    sortino=f_data['sortino']
                ))
            self.factor_pool.factors = self.factors
            
            # 恢复模型/权重
            if model_data.get('lgbm_combiner'):
                self.lgbm_combiner = model_data['lgbm_combiner']
                self.use_lgbm = True
                logger.info("✅ LightGBM Model Loaded")
            elif model_data.get('weights'):
                self.weights = torch.tensor(model_data['weights'])
                logger.info("✅ Linear Weights Loaded")
                
        else:
            # 正常训练流程
            logger.info("\n�📦 Phase 1: 构建因子池")
            self.factor_pool = FactorPool(
                ticker=self.ticker,
                pool_size=self.pool_size,
                iterations_per_factor=self.factor_iterations
            )
            self.factors = self.factor_pool.build()
        
        # 获取并显示股票名称
        stock_name = self.factor_pool.miner.loader.get_stock_name()
        logger.info(f"   股票名称: {stock_name}")
        
        if len(self.factors) < 1:
            logger.error("因子数量不足")
            return {'error': '因子数量不足'}
            
        # 准备数据矩阵
        factor_matrix = self.factor_pool.get_factor_matrix()
        
        # 如果是预测模式，直接跳转
        if self.predict_mode:
            return self._run_prediction(factor_matrix)

        if not self.load_path:
            # ========== Phase 2: 优化权重 (Training Only) ==========
            logger.info("\n⚖️ Phase 2: 优化因子权重")
            target_ret = self.factor_pool.get_target_returns()
            split_idx = self.factor_pool.get_split_idx()
            
            self.weights, train_sortino = self.optimizer.optimize(
                factor_matrix, target_ret, split_idx
            )
        
        # 评估测试集
        self.combined_signal, test_sortino = self.optimizer.evaluate_combination(
            factor_matrix, self.weights, target_ret, split_idx
        )
        
        # 如果启用 LightGBM，则覆盖上述结果
        if self.use_lgbm:
            logger.info(f"\n🧠 Phase 2.5: LightGBM 模型训练 (非线性合成)")
            
            # 训练模型
            val_score = self.lgbm_combiner.train(factor_matrix, target_ret)
            
            # 生成全量预测
            self.combined_signal = self.lgbm_combiner.predict(factor_matrix)
            
            # 获取特征重要性作为 "权重" 展示
            importance = self.lgbm_combiner.get_feature_importance()
            self.weights = torch.tensor(
                importance, 
                device=factor_matrix.device, 
                dtype=torch.float32
            )
            
            # 计算 Sortino (基于预测信号)
            # 注意: LightGBM 预测的是 next_ret, 信号本身就是预测收益
            # 这里简单用预测收益作为信号，评估其效果
            period_ret = self.combined_signal[split_idx:] * target_ret[split_idx:]
            downside = period_ret[period_ret < 0].pow(2).mean().sqrt()
            test_sortino = (period_ret.mean() / (downside + 1e-9)).item() * np.sqrt(252)
            
            logger.info(f"   LightGBM Validation RMSE: {val_score:.6f}")

        # 如果启用滚动优化，则覆盖上述结果 (优先级高于 LGBM ? 还是互斥? 假设互斥或 Rolling 优先)
        # 这里逻辑是: 若 use_rolling 则用 rolling, 若 use_lgbm 且 not use_rolling 则用 lgbm
        # 用户不应同时开启，或者在此处明确优先级
        if self.use_rolling and not self.use_lgbm:
            logger.info(f"\n🌊 Phase 2.5: 滚动权重优化 (Lookback={self.rolling_lookback})")
            # 注意：滚动优化直接返回全量的 dynamic signal
            self.combined_signal, self.weights_df = self.rolling_optimizer.optimize(
                factor_matrix, target_ret, start_idx=split_idx
            )
            # 为了兼容后续逻辑，self.weights 取最后时刻的权重
            # 或者取平均权重用于展示
            self.weights = torch.tensor(
                self.weights_df.mean().values, 
                device=factor_matrix.device, 
                dtype=torch.float32
            )
            test_sortino = 0.0 # TODO: Calculate dynamic sortino
        
        
        logger.info(f"   训练集 Sortino: {train_sortino:.4f}")

        # 保存模型
        if self.save_path:
            self.persister.save(
                path=self.save_path,
                ticker=self.ticker,
                factors=self.factors,
                lgbm_combiner=self.lgbm_combiner if self.use_lgbm else None,
                weights=self.weights.tolist() if self.weights is not None else None
            )
        
        # 如果是加载模式但不是预测模式，我们需要生成 combined_signal 用于回测
        if self.load_path and self.combined_signal is None:
             if self.use_lgbm:
                 self.combined_signal = self.lgbm_combiner.predict(factor_matrix)
                 # Mock weights for display
                 importance = self.lgbm_combiner.get_feature_importance()
                 self.weights = torch.tensor(importance, device=factor_matrix.device)
             else:
                 self.combined_signal = (factor_matrix * self.weights).sum(dim=1)
        
        target_ret = self.factor_pool.get_target_returns()
        split_idx = self.factor_pool.get_split_idx()
        
        # ========== Phase 3: 模拟交易 (Vectorized) ==========
        logger.info("\n💰 Phase 3: 模拟交易 (Vectorized)")
        prices_df = self.factor_pool.get_prices_df()
        
        # 使用近 test_days 天作为测试期
        total_len = len(self.combined_signal)
        test_start = max(split_idx, total_len - self.test_days)
        
        test_signal = self.combined_signal[test_start:].cpu().numpy()
        test_prices = prices_df.iloc[test_start:]
        test_dates = test_prices['trade_date']
        
        # 1. 设置上下文 (供 data.get 使用，尽管这里我们直接传 position)
        data.set_universe(self.ticker)
        
        # 2. 构建 Position
        # 信号 > 0 即持有 (简化逻辑)
        position = pd.Series(test_signal, index=pd.to_datetime(test_dates))
        position = (position > 0).astype(float)
        
        # 3. 运行回测
        result = sim(position, name=f"MultiFactor-{self.ticker}")
        
        # 4. 提取结果
        self.equity_curve = result.equity.values
        results = self._calculate_results_vectorized(result, test_prices)
        
        self._print_results(results)
        
        # 生成报告
        self._generate_report(test_prices, test_signal, results)
        
        # 清理
        self.factor_pool.close()
        
        return results
    
    def _calculate_results(self, test_prices) -> Dict:
        """计算回测结果"""
        equity = np.array(self.equity_curve)
        
        final_value = equity[-1]
        total_return = (final_value / self.initial_capital - 1) * 100
        
        # 最大回撤
        peak = np.maximum.accumulate(equity)
        drawdown = (peak - equity) / peak
        max_drawdown = np.max(drawdown) * 100
        
        # 年化收益
        days = len(equity)
        annual_return = ((final_value / self.initial_capital) ** (252 / days) - 1) * 100
        
        # 胜率（日收益 > 0）
        daily_ret = np.diff(equity) / equity[:-1]
        win_rate = (daily_ret > 0).sum() / len(daily_ret) * 100
        
        # 交易统计
        trade_summary = self.position_mgr.get_trades_summary()
        
        return {
            'initial_capital': self.initial_capital,
            'final_value': final_value,
            'total_return': total_return,
            'annual_return': annual_return,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'test_days': days,
            'num_factors': len(self.factors),
            'factors': [f.formula for f in self.factors],
            'weights': self.weights.cpu().numpy().tolist(),
            'trade_summary': trade_summary,
            'equity_curve': equity
        }
    
    def _print_results(self, results: Dict):
        """打印结果"""
        logger.info("\n" + "=" * 60)
        logger.info("📊 回测结果")
        logger.info("=" * 60)
        logger.info(f"初始资金    : {results['initial_capital']:,.0f} 元")
        logger.info(f"期末资金    : {results['final_value']:,.0f} 元")
        logger.info(f"总收益率    : {results['total_return']:.2f}%")
        logger.info(f"年化收益    : {results['annual_return']:.2f}%")
        logger.info(f"最大回撤    : {results['max_drawdown']:.2f}%")
        logger.info(f"胜率        : {results['win_rate']:.2f}%")
        logger.info(f"测试天数    : {results['test_days']}")
        
        logger.info(f"\n📈 因子组合 ({results['num_factors']} 个):")
        for i, (formula, weight) in enumerate(zip(results['factors'], results['weights'])):
            logger.info(f"  {i+1}. [{weight:.3f}] {formula}")
        
        ts = results['trade_summary']
        logger.info(f"\n📋 交易统计:")
        logger.info(f"  总交易次数: {ts['total_trades']}")
        logger.info(f"  买入次数  : {ts.get('buy_count', 0)}")
        logger.info(f"  卖出次数  : {ts.get('sell_count', 0)}")
    
    def _generate_report(self, test_prices, test_signal, results):
        """生成 HTML 报告"""
        try:
            target_ret = self.factor_pool.get_target_returns()
            split_idx = self.factor_pool.get_split_idx()
            factor_values = self.combined_signal.cpu().numpy()
            
            if self.use_lgbm:
                formula_desc = "LightGBM Model (Non-linear Combination)"
            else:
                formula_desc = " + ".join([
                    f"{w:.3f} * ({f})" 
                    for w, f in zip(results['weights'], results['factors'])
                ])
            
            # 获取股票名称
            stock_name = self.factor_pool.miner.loader.get_stock_name()
            
            # 根据报告类型调用不同生成器
            if self.use_pro_report:
                report_path = self.report_gen.generate(
                    ticker=self.ticker,
                    formula=formula_desc,
                    prices_df=self.factor_pool.get_prices_df(),
                    factor=factor_values,
                    target_ret=target_ret.cpu().numpy(),
                    train_split=split_idx,
                    sortino=results.get('annual_return', 0) / 10.0,
                    stock_name=stock_name
                )
            else:
                report_path = self.report_gen.generate(
                    ticker=self.ticker,
                    formula=formula_desc,
                    prices_df=self.factor_pool.get_prices_df(),
                    factor=factor_values,
                    target_ret=target_ret.cpu().numpy(),
                    train_split=split_idx,
                    sortino=results.get('annual_return', 0) / 10.0,
                )
            
            logger.success(f"📊 报告已生成: {report_path}")
            
            # 自动打开报告
            try:
                import os
                webbrowser.open('file://' + os.path.abspath(report_path))
            except Exception:
                pass  # 无法打开也不影响
            
        except Exception as e:
            logger.error(f"❌ 报告生成失败: {e}")
            import traceback
            logger.error(traceback.format_exc())

    def _run_prediction(self, factor_matrix) -> Dict:
        """运行预测"""
        logger.info("\n🔮 预测模式 (Prediction Mode)")
        
        # 根据模型生成信号
        if self.use_lgbm:
            signals = self.lgbm_combiner.predict(factor_matrix)
        else:
            signals = (factor_matrix * self.weights).sum(dim=1)
            
        last_signal = signals[-1].item()
        
        # 获取最后一天日期
        final_date = self.factor_pool.miner.loader.df.iloc[-1]['trade_date']
        
        logger.info(f"📅 最后数据日期: {final_date}")
        logger.info(f"📊 预测信号值  : {last_signal:.4f}")
        
        action = "HOLD"
        if last_signal > 0.05: # 阈值可调
            action = "BUY/LONG" 
        elif last_signal < -0.05:
            action = "SELL/SHORT"
            
        logger.success(f"🚀 明日建议: {action} (Signal: {last_signal:.4f})")
        
        return {'signal': last_signal, 'action': action, 'date': final_date}

    def _calculate_results_vectorized(self, result, test_prices) -> Dict:
        """计算回测结果 (from BacktestResult)"""
        equity = result.equity.values
        stats = result.get_stats()
        
        final_value = self.initial_capital * equity[-1]
        
        return {
            'initial_capital': self.initial_capital,
            'final_value': final_value,
            'total_return': (equity[-1] - 1) * 100,
            'annual_return': stats['cagr'] * 100,
            'max_drawdown': stats['max_drawdown'] * 100,
            'win_rate': 0.0, # 暂时无法直接从 simple sim 获取准确胜率，需后续增强 sim
            'test_days': len(equity),
            'num_factors': len(self.factors),
            'factors': [f.formula for f in self.factors],
            'weights': self.weights.cpu().numpy().tolist(),
            'trade_summary': {'total_trades': result.stats['trades']}, # 简化
            'equity_curve': equity * self.initial_capital # 转换为金额
        }


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='多因子组合交易系统')
    parser.add_argument('--ticker', type=str, default='600519', help='股票代码')
    parser.add_argument('--capital', type=float, default=100000, help='初始资金')
    parser.add_argument('--pool-size', type=int, default=10, help='因子池大小')
    parser.add_argument('--factor-iter', type=int, default=50, help='因子训练迭代')
    parser.add_argument('--weight-iter', type=int, default=1000, help='权重优化迭代')
    parser.add_argument('--test-days', type=int, default=252, help='测试天数')
    parser.add_argument('--rolling', action='store_true', help='启用滚动权重优化')
    parser.add_argument('--lookback', type=int, default=252, help='滚动窗口长度')
    parser.add_argument('--rebalance', type=int, default=20, help='滚动调仓周期')
    parser.add_argument('--use-lgbm', action='store_true', help='使用 LightGBM 模型')
    parser.add_argument('--save', type=str, help='保存模型路径')
    parser.add_argument('--load', type=str, help='加载模型路径')
    parser.add_argument('--predict', action='store_true', help='预测模式 (不进行回测)')
    parser.add_argument('--simple-report', action='store_true', help='使用简单报告 (默认专业报告)')
    
    args = parser.parse_args()
    
    trader = MultiFactorTrader(
        ticker=args.ticker,
        initial_capital=args.capital,
        pool_size=args.pool_size,
        factor_iterations=args.factor_iter,
        weight_iterations=args.weight_iter,
        test_days=args.test_days,
        use_rolling=args.rolling,
        rolling_lookback=args.lookback,
        rolling_rebalance=args.rebalance,
        use_lgbm=args.use_lgbm,
        save_path=args.save,
        load_path=args.load,
        predict_mode=args.predict,
        use_pro_report=not getattr(args, 'simple_report', False)  # 默认专业报告
    )
    
    results = trader.run()
    
    logger.success("\n✅ 多因子组合交易完成!")


if __name__ == '__main__':
    main()
