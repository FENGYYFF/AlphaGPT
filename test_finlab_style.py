from quant_engine import data
from quant_engine.backtest_vectorized import sim
from quant_engine.config import config

# 设置测试股票
ticker = "600519"
config.DEFAULT_TICKER = ticker
data.set_universe(ticker)

print(f"Testing FinLab-style API for {ticker}...")

# 1. Test data.get
print("Fetching data...")
close = data.get("price:close")
print(f"Close price shape: {close.shape}")
print(close.tail())

# 2. Create a simple strategy (MA Crossover)
print("\nCalculating Moving Averages...")
ma20 = close.rolling(20).mean()
ma60 = close.rolling(60).mean()

entries = (close > ma20) & (ma20 > ma60)
exits = close < ma20

# 简单持仓逻辑: 信号出现即持有
position = entries 

print(f"Position shape: {position.shape}")

# 3. Test sim
print("\nRunning Backtest...")
report = sim(position, name="MA Strategy Test")
report.display()

stats = report.get_stats()
if stats['cagr'] != 0:
    print("\n✅ Verification Successful!")
else:
    print("\n❌ Verification Warning: CAGR is 0 (might be flat or short period)")
