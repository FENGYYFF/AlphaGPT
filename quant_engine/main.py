"""
AlphaGPT A股量化因子挖掘 - 主程序入口

用法:
    python -m quant_engine.main --ticker 600519
    python -m quant_engine.main --ticker 300015 --iterations 200
"""
import argparse
import numpy as np
from loguru import logger

from .miner import DeepQuantMiner
from .config import config
from .report import ReportGenerator


def main():
    parser = argparse.ArgumentParser(description='AlphaGPT A股因子挖掘')
    parser.add_argument('--ticker', type=str, default=config.DEFAULT_TICKER,
                        help='股票/ETF/指数代码 (默认: 511260.SH)')
    parser.add_argument('--iterations', type=int, default=config.TRAIN_ITERATIONS,
                        help='训练迭代次数 (默认: 400)')
    parser.add_argument('--no-mongo', action='store_true',
                        help='禁用 MongoDB 缓存，使用文件缓存')
    parser.add_argument('--no-report', action='store_true',
                        help='不生成 HTML 报告')
    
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
        miner.save_best_formula()
        
        # 生成 HTML 报告
        if not args.no_report and miner.best_formula_tokens:
            logger.info("\n" + "="*60)
            logger.info("📊 生成可视化报告...")
            logger.info("="*60)
            
            # 获取因子值
            factor = miner.execute_formula(miner.best_formula_tokens)
            
            if factor is not None:
                # 生成报告
                report_gen = ReportGenerator()
                report_path = report_gen.generate(
                    ticker=args.ticker,
                    formula=miner.decode_formula(),
                    prices_df=miner.loader.df,
                    factor=factor.cpu().numpy(),
                    target_ret=miner.target_ret.cpu().numpy(),
                    train_split=miner.split_idx,
                    sortino=miner.best_sortino,
                    cost_rate=config.COST_RATE
                )
                
                logger.success(f"🌐 打开报告: {report_path}")
            else:
                logger.warning("无法生成报告：因子执行失败")
        
        # 控制台摘要
        logger.info("\n" + "="*60)
        logger.info("📋 回测摘要")
        logger.info("="*60)
        
        report = miner.evaluate_oos()
        
        if 'error' not in report:
            logger.info(f"最佳公式    : {miner.decode_formula()}")
            logger.info(f"Sortino     : {miner.best_sortino:.2f}")
            logger.info(f"总收益率    : {report['total_return']}")
            logger.info(f"最大回撤    : {report['max_drawdown']}")
            logger.info(f"Sharpe 比率 : {report['sharpe_ratio']}")
            logger.info(f"胜率        : {report['win_rate']}")
        else:
            logger.warning(f"评估失败: {report['error']}")
            
    finally:
        miner.close()
        logger.info("✅ 程序结束")


if __name__ == '__main__':
    main()
