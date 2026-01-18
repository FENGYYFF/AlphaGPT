import torch
import pandas as pd
from typing import Tuple, List
from .config import config

# List of basic feature names
# We use numeric features that are pre-calculated
FEATURE_NAMES = [
    "OPEN", "HIGH", "LOW", "CLOSE", "VOLUME", "VWAP", "RETURNS"
]
NUM_FEATURES = len(FEATURE_NAMES)

def compute_features(df: pd.DataFrame) -> Tuple[torch.Tensor, pd.DataFrame]:
    """
    Compute basic features from DataFrame and convert to Tensor.
    
    Args:
        df: DataFrame with columns 'open', 'high', 'low', 'close', 'vol'
    
    Returns:
        feature_tensor: (Time, Num_Features)
        df_processed: Processed DataFrame
    """
    df = df.copy()
    
    # Ensure columns exist
    required = ['open', 'high', 'low', 'close', 'vol']
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")
            
    # Calculate VWAP if not present
    if 'vwap' not in df.columns:
        if 'amount' in df.columns:
            df['vwap'] = df['amount'] / (df['vol'] + 1e-6)
        else:
            # Approx VWAP
            df['vwap'] = (df['close'] + df['high'] + df['low']) / 3.0
            
    # Calculate Returns
    df['returns'] = df['close'].pct_change().fillna(0)
    
    # Normalize features?
    # For training stable Transformers, normalization is important.
    # But for "Alpha101" formula mining, we usually want RAW values for the starting point, 
    # but the model consumes normalized values to output ACTIONS.
    # The `execute_formula` uses `feat_tensor`. 
    # If the formula says "CLOSE - OPEN", we expect raw prices (or log prices), not Z-scored prices.
    # However, if we put Raw Prices into the tensor, the model might struggle to learn if the scale varies wildly.
    # BUT, `execute_formula` is used to EVALUATE the generated formula.
    # So `feat_tensor` MUST be the values the FORMULA sees.
    # Formulas like `rank(close)` work on raw close. `delta(close)` works on raw close.
    # So `feat_tensor` should contain RAW (or Log) Pre-processed features.
    
    # Let's standardize on using Log prices for O/H/L/C/VWAP to stabilize, or just Raw?
    # Alpha101 usually assumes Raw prices.
    
    # Note: miner.py `execute_formula` uses `self.feat_tensor`.
    # So we should put the raw series there.
    # But PyTorch training usually likes small numbers. 
    # The `model.py` takes `curr_inp` which are INTEGERS (tokens). 
    # The `feat_tensor` is used ONLY for `execute_formula` (evaluation), NOT as input to the Transformer.
    # The Transformer input is just the token sequence it generated so far.
    # So `feat_tensor` SHOULD remain raw (or log-raw) for valid financial calculation.
    
    # Construct tensor
    # Order must match FEATURE_NAMES
    
    # 1. Open
    # 2. High
    # 3. Low
    # 4. Close
    # 5. Volume (maybe log volume?) -> Alpha101 uses `log(volume)`. Let's keep Volume raw, formula can log it.
    # 6. VWAP
    # 7. Returns
    
    data_list = []
    data_list.append(df['open'].values)
    data_list.append(df['high'].values)
    data_list.append(df['low'].values)
    data_list.append(df['close'].values)
    data_list.append(df['vol'].values)
    data_list.append(df['vwap'].values)
    data_list.append(df['returns'].values)
    
    # Stack: (7, T) -> (T, 7)
    import numpy as np
    data_arr = np.stack(data_list, axis=1) # (T, 7)
    
    feat_tensor = torch.tensor(data_arr, dtype=torch.float32, device=config.DEVICE)
    
    # Replace NaNs
    feat_tensor = torch.nan_to_num(feat_tensor)
    
    return feat_tensor, df

def compute_target_returns(df: pd.DataFrame, period: int = 1) -> torch.Tensor:
    """
    Compute target predicted returns (e.g. next day return)
    
    Args:
        df: DataFrame
        period: Forward period
        
    Returns:
        target_tensor: (Time,)
    """
    # We want to predict Future Return
    # Return_{t+1} = (Close_{t+1} - Close_t) / Close_t
    # shift(-period)
    
    future_close = df['close'].shift(-period)
    target = (future_close - df['close']) / df['close']
    target = target.fillna(0)
    
    return torch.tensor(target.values, dtype=torch.float32, device=config.DEVICE)
