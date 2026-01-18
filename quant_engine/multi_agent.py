"""
AlphaGPT 多 Agent 分析入口

用法:
    python -m quant_engine.multi_agent --ticker 600519
    python -m quant_engine.multi_agent --ticker 300015 --no-alpha  # 跳过因子挖掘
    python -m quant_engine.multi_agent --ticker 000001 --no-llm    # 不使用 LLM
"""
import asyncio
import argparse
import json
from loguru import logger

from .orchestrator import AgentOrchestrator


def main():
    parser = argparse.ArgumentParser(description='AlphaGPT 多 Agent 分析')
    parser.add_argument('--ticker', type=str, required=True,
                        help='股票代码')
    parser.add_argument('--iterations', type=int, default=50,
                        help='因子挖掘迭代次数 (默认: 50)')
    parser.add_argument('--no-alpha', action='store_true',
                        help='跳过因子挖掘（加快速度）')
    parser.add_argument('--no-llm', action='store_true',
                        help='不使用 LLM 决策（使用规则投票）')
    parser.add_argument('--output', type=str, default='analysis_result.json',
                        help='分析结果输出路径')
    
    args = parser.parse_args()
    
    logger.info(f"{'='*60}")
    logger.info(f"AlphaGPT 多 Agent 分析系统")
    logger.info(f"标的: {args.ticker}")
    logger.info(f"因子挖掘: {'禁用' if args.no_alpha else '启用'}")
    logger.info(f"LLM 决策: {'禁用' if args.no_llm else '启用'}")
    logger.info(f"{'='*60}")
    
    # 创建编排器
    orchestrator = AgentOrchestrator(
        enable_alpha=not args.no_alpha,
        enable_technical=True,
        enable_llm=not args.no_llm,
        factor_iterations=args.iterations
    )
    
    # 运行分析
    result = asyncio.run(orchestrator.analyze(args.ticker))
    
    # 输出结果
    logger.info("\n" + "="*60)
    logger.info("📊 分析结果汇总")
    logger.info("="*60)
    
    # 各 Agent 信号
    for sig in result.get('signals', []):
        logger.info(f"[{sig.agent_name}] {sig.signal_type.value} | 置信度: {sig.confidence:.2f} | 分数: {sig.score:.2f}")
    
    # 最终决策
    decision = result.get('final_decision', {})
    if decision:
        logger.info("-"*60)
        dec = decision.get('decision', decision.get('signal', 'hold'))
        conf = decision.get('confidence', 0)
        logger.info(f"🎯 最终决策: {dec.upper()} (置信度: {conf:.2f})")
        
        if 'position_size' in decision:
            logger.info(f"   建议仓位: {decision['position_size']:.1%}")
        
        if 'reasoning' in decision:
            logger.info(f"   理由: {decision['reasoning'][:100]}...")
    
    # 风险信息
    risk = result.get('risk', {})
    if risk and 'metadata' in risk:
        meta = risk['metadata']
        logger.info("-"*60)
        logger.info(f"⚠️ 风险管理:")
        if 'position_pct' in meta:
            logger.info(f"   建议仓位: {meta['position_pct']:.1%}")
        if 'stop_loss' in meta and meta['stop_loss'] > 0:
            logger.info(f"   止损价: {meta['stop_loss']:.2f}")
        if 'take_profit' in meta and meta['take_profit'] > 0:
            logger.info(f"   止盈价: {meta['take_profit']:.2f}")
    
    # 保存结果
    # 转换 Signal 对象为字典
    output_result = {
        'ticker': result['ticker'],
        'signals': [s.to_dict() for s in result.get('signals', [])],
        'final_decision': result.get('final_decision'),
        'errors': result.get('errors', [])
    }
    
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(output_result, f, ensure_ascii=False, indent=2, default=str)
    
    logger.info(f"\n📁 结果已保存: {args.output}")
    logger.info("✅ 分析完成")


if __name__ == '__main__':
    main()
