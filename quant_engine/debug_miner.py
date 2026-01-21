import torch
from quant_engine.data_loader import DataLoader
from quant_engine.features import compute_features, compute_target_returns
from quant_engine.operators import *
from quant_engine.backtest import Backtest
from loguru import logger
import sys

def debug_system():
    logger.add(sys.stderr, format="{time} {level} {message}", level="INFO")
    
    logger.info("🔍 STAGE 1: Data Loading")
    loader = DataLoader(ticker='600519') # Moutai
    df = loader.load()
    if df is None or df.empty:
        logger.error("Data load failed!")
        return
    logger.info(f"Data Loaded: {len(df)} rows")
    
    logger.info("🔍 STAGE 2: Feature Computation")
    feat_tensor, _ = compute_features(df)
    target_ret = compute_target_returns(df)
    logger.info(f"Features: {feat_tensor.shape}, Target: {target_ret.shape}")
    
    # Check for NaNs
    if torch.isnan(feat_tensor).any():
        logger.warning(f"NaNs found in features! Count: {torch.isnan(feat_tensor).sum()}")
        feat_tensor = torch.nan_to_num(feat_tensor)
        
    logger.info("🔍 STAGE 3: Manual Factor Construction")
    # Let's manually build a Momentum Factor: Return_20 (Close / Lag(Close, 20) - 1)
    # Using operators: DIV(SUB(CLOSE, DELAY(CLOSE, 20)), DELAY(CLOSE, 20))
    # CLOSE is index 3
    
    CLOSE = feat_tensor[:, 3]
    OPEN = feat_tensor[:, 0]
    VOL = feat_tensor[:, 4]
    
    # Test 1: Simple MA Crossover
    # Factor = CLOSE - SMA(CLOSE, 20)
    sma_20 = SMA(CLOSE, 20)
    factor_ma = CLOSE - sma_20
    
    logger.info(f"Factor MA statistics: Mean={factor_ma.mean():.4f}, Std={factor_ma.std():.4f}")
    if torch.isnan(factor_ma).all():
        logger.error("Factor MA is all NaN!")
    
    # Test 2: Alpha101 style CORR
    # Factor = CORR(CLOSE, VOL, 20)
    factor_corr = CORR(CLOSE, VOL, 20)
    logger.info(f"Factor CORR statistics: Mean={factor_corr.nanmean():.4f}, Std={torch.nan_to_num(factor_corr).std():.4f}")
    
    # Check if we have valid values
    valid_count = (~torch.isnan(factor_corr)).sum()
    logger.info(f"Factor CORR Valid Count: {valid_count}/{len(factor_corr)}")
    
    logger.info("🔍 STAGE 4: Backtest Evaluation")
    backtest = Backtest()
    
    # Evaluate MA Factor
    score_ma, ret_ma = backtest.evaluate(factor_ma, target_ret)
    logger.info(f"MA Factor Score: Sortino={score_ma:.4f}, TotalRet={ret_ma:.4%}")
    
    # Evaluate Random Noise
    factor_noise = torch.randn_like(CLOSE)
    score_noise, _ = backtest.evaluate(factor_noise, target_ret)
    logger.info(f"Noise Factor Score: Sortino={score_noise:.4f}")
    
    if score_ma.item() == -2.0 and score_noise.item() == -2.0:
        logger.critical("🚨 SYSTEM BUG: Even simple factors return -2.0!")
        logger.info("Checking why... Inspecting Backtest logic")
        
        # Simulating Backtest logic step-by-step
        train_split = int(len(CLOSE) * 0.8)
        f = factor_ma[:train_split]
        
        sig = torch.tanh(f)
        pos = torch.sign(sig)
        
        logger.info(f"Signal sample: {sig[100:105]}")
        logger.info(f"Position sample: {pos[100:105]}")
        logger.info(f"Position Non-Zero Count: {(pos != 0).sum()}/{len(pos)}")
        
        if (pos == 0).all():
            logger.error("Positions are all ZERO. Check if factor values are too small or NaN.")
            
    else:
        logger.success("✅ System Logic seems OK. Factors can produce score != -2.0")

if __name__ == "__main__":
    debug_system()
