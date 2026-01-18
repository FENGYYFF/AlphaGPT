"""
AlphaGPT A股量化因子挖掘 - 主程序入口

用法:
    python -m quant_engine.main --ticker 511260.SH
    python -m quant_engine.main --ticker 000300.SH --iterations 200
"""
import argparse
import matplotlib.pyplot as plt
from loguru import logger

from .miner import DeepQuantMiner
from .config import config


def main():
    parser = argparse.ArgumentParser(description='AlphaGPT A股因子挖掘')
    parser.add_argument('--ticker', type=str, default=config.DEFAULT_TICKER,
                        help='股票/ETF/指数代码 (默认: 511260.SH)')
    parser.add_argument('--iterations', type=int, default=config.TRAIN_ITERATIONS,
                        help='训练迭代次数 (默认: 400)')
    parser.add_argument('--no-mongo', action='store_true',
                        help='禁用 MongoDB 缓存，使用文件缓存')
    parser.add_argument('--output', type=str, default='best_formula.json',
                        help='最佳公式输出路径')
    
    args = parser.parse_args()
    
    logger.info(f"{'='*60}")
    logger.info(f"AlphaGPT A股因子挖掘器")
    logger.info(f"标的: {args.ticker}")
    logger.info(f"迭代: {args.iterations}")
    logger.info(f"设备: {config.DEVICE}")
    logger.info(f"{'='*60}")
    
    # 初始化挖掘器
    miner = DeepQuantMiner(
        ticker=args.ticker,
        use_mongo=not args.no_mongo
    )
    
    try:
        # 训练
        miner.train(iterations=args.iterations)
        
        # 保存最佳公式
        miner.save_best_formula(args.output)
        
        # 样本外评估
        logger.info("\n" + "="*60)
        logger.info("🔬 样本外评估 (Out-of-Sample)")
        logger.info("="*60)
        
        report = miner.evaluate_oos()
        
        if 'error' not in report:
            logger.info(f"总收益率    : {report['total_return']}")
            logger.info(f"年化收益率  : {report['annual_return']}")
            logger.info(f"年化波动率  : {report['volatility']}")
            logger.info(f"Sharpe 比率 : {report['sharpe_ratio']}")
            logger.info(f"最大回撤    : {report['max_drawdown']}")
            logger.info(f"Calmar 比率 : {report['calmar_ratio']}")
            logger.info(f"胜率        : {report['win_rate']}")
            logger.info(f"平均换手    : {report['avg_turnover']}")
            
            # 绘制净值曲线
            if 'equity_curve' in report:
                plt.style.use('bmh')
                plt.figure(figsize=(12, 6))
                plt.plot(report['equity_curve'], linewidth=1.5)
                plt.title(f'策略净值曲线 - {args.ticker}')
                plt.xlabel('交易日')
                plt.ylabel('净值')
                plt.grid(True)
                plt.tight_layout()
                
                chart_path = 'strategy_performance.png'
                plt.savefig(chart_path, dpi=150)
                logger.info(f"📈 净值曲线已保存: {chart_path}")
        else:
            logger.warning(f"评估失败: {report['error']}")
            
    finally:
        miner.close()
        logger.info("✅ 程序结束")


if __name__ == '__main__':
    main()
