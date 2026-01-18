import torch
from .operators import *
from .features import FEATURE_NAMES

class AlphaFactors:
    """
    Alpha101 / Alpha191 Factors implemented in PyTorch
    """
    def __init__(self, feat_tensor: torch.Tensor):
        """
        Args:
            feat_tensor: (Time, Features) tensor from features.py
        """
        self.feat_tensor = feat_tensor
        
        # Unpack features for easy access
        # "OPEN", "HIGH", "LOW", "CLOSE", "VOLUME", "VWAP", "RETURNS"
        self.OPEN = feat_tensor[:, 0]
        self.HIGH = feat_tensor[:, 1]
        self.LOW = feat_tensor[:, 2]
        self.CLOSE = feat_tensor[:, 3]
        self.VOLUME = feat_tensor[:, 4]
        self.VWAP = feat_tensor[:, 5]
        self.RETURNS = feat_tensor[:, 6]
        
    def alpha001(self):
        # (rank(Ts_ArgMax(SignedPower(((returns < 0) ? stddev(returns, 20) : close), 2.), 5)) -0.5)
        # SignedPower(x, 2) is just x^2 * sign(x) usually? Or just x^2? 
        # Original: inner ** 2.
        
        cond = LT(self.RETURNS, torch.zeros_like(self.RETURNS))
        std_ret = STD(self.RETURNS, 20)
        
        inner = IF(cond, std_ret, self.CLOSE)
        
        # Ts_ArgMax(inner^2, 5)
        # Note: TS_ARGMAX in operators returns 1-based index (1..5)
        idx = TS_ARGMAX(inner ** 2, 5)
        
        return RANK(idx) - 0.5

    def alpha002(self):
        # (-1 * correlation(rank(delta(log(volume), 2)), rank(((close - open) / open)), 6))
        
        delta_log_vol = DELTA(LOG(self.VOLUME), 2)
        rank_vol = RANK(delta_log_vol)
        
        ret_open = (self.CLOSE - self.OPEN) / (self.OPEN + 1e-6)
        rank_ret = RANK(ret_open)
        
        return -1 * CORR(rank_vol, rank_ret, 6)

    def alpha003(self):
        # (-1 * correlation(rank(open), rank(volume), 10))
        return -1 * CORR(RANK(self.OPEN), RANK(self.VOLUME), 10)
        
    def alpha004(self):
        # (-1 * Ts_Rank(rank(low), 9))
        return -1 * TS_RANK(RANK(self.LOW), 9)

    def alpha005(self):
        # (rank((open - (sum(vwap, 10) / 10))) * (-1 * abs(rank((close - vwap)))))
        # sum(vwap, 10)/10 is SMA(vwap, 10)
        
        p1 = RANK(self.OPEN - SMA(self.VWAP, 10))
        p2 = -1 * ABS(RANK(self.CLOSE - self.VWAP))
        
        return p1 * p2

    def alpha006(self):
        # (-1 * correlation(open, volume, 10))
        return -1 * CORR(self.OPEN, self.VOLUME, 10)

    def alpha007(self):
        # ((adv20 < volume) ? ((-1 * ts_rank(abs(delta(close, 7)), 60)) * sign(delta(close, 7))) : (-1* 1))
        
        adv20 = SMA(self.VOLUME, 20)
        cond = LT(adv20, self.VOLUME)
        
        delta_close_7 = DELTA(self.CLOSE, 7)
        
        val_true = -1 * TS_RANK(ABS(delta_close_7), 60) * SIGN(delta_close_7)
        val_false = -1.0
        
        # Broadcasting scalar -1.0 to tensor
        val_false_tensor = torch.full_like(self.CLOSE, val_false)
        
        return IF(cond, val_true, val_false_tensor)

    def alpha009(self):
         # ((0 < ts_min(delta(close, 1), 5)) ? delta(close, 1) : ((ts_max(delta(close, 1), 5) < 0) ? delta(close, 1) : (-1 * delta(close, 1))))
         
         delta_close = DELTA(self.CLOSE, 1)
         ts_min_delta = TS_MIN(delta_close, 5)
         ts_max_delta = TS_MAX(delta_close, 5)
         
         cond1 = GT(ts_min_delta, 0)
         cond2 = LT(ts_max_delta, 0)
         
         # Logic: if cond1 or cond2 -> delta_close, else -delta_close
         cond_final = OR(cond1, cond2)
         
         return IF(cond_final, delta_close, -1 * delta_close)

    def alpha012(self):
        # (sign(delta(volume, 1)) * (-1 * delta(close, 1)))
        return SIGN(DELTA(self.VOLUME, 1)) * (-1 * DELTA(self.CLOSE, 1))

    # ... Add more alphas as needed ...
    
    def get_all_factors(self):
        """Returns a dict of all implemented alpha values"""
        methods = [m for m in dir(self) if m.startswith('alpha')]
        factors = {}
        for m in methods:
            try:
                factors[m] = getattr(self, m)()
            except Exception as e:
                # factors[m] = None
                pass
        return factors
