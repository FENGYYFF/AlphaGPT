# AlphaGPT 技术原理详解

## 核心理念

AlphaGPT 的核心是 **自动因子挖掘**：使用 Transformer + 强化学习自动生成"交易公式"，而不是人工设计规则。

---

## 完整流程图

```mermaid
flowchart TB
    subgraph 数据层
        A[akshare API] --> B[OHLCV 原始数据]
        B --> C[MongoDB 缓存]
    end
    
    subgraph 特征工程
        C --> D[计算 5 个基础因子]
        D --> E["RET: 日收益率"]
        D --> F["RET5: 5日收益率"]
        D --> G["VOL_CHG: 量能变化"]
        D --> H["V_RET: 量价共振"]
        D --> I["TREND: 趋势偏离"]
    end
    
    subgraph AlphaGPT 模型
        J[Transformer Encoder] --> K[生成 Token 序列]
        K --> L["公式: ADD, MUL, MA20..."]
        L --> M[Polish Notation 公式]
    end
    
    subgraph 强化学习训练
        M --> N[执行公式得到因子值]
        N --> O[回测计算 Sortino]
        O --> P{Sortino > 历史最佳?}
        P -->|是| Q[更新最佳公式]
        P -->|否| R[丢弃]
        Q --> S[策略梯度更新模型]
        R --> S
        S --> J
    end
    
    subgraph 输出
        Q --> T["最佳公式: ADD(TREND, ABS(RET5))"]
        T --> U[回测报告 + 净值曲线]
    end
```

---

## 第一步：数据获取与特征工程

### 原始数据
```
日期        开盘    最高    最低    收盘    成交量
20240101   1800    1820    1790    1810    50000
20240102   1815    1830    1800    1825    55000
...
```

### 计算 5 个基础因子

| 因子 | 公式 | 含义 |
|-----|------|------|
| `RET` | `(close[t] - close[t-1]) / close[t-1]` | 日收益率 |
| `RET5` | `(close[t] - close[t-5]) / close[t-5]` | 5日动量 |
| `VOL_CHG` | `vol[t] / MA(vol, 20) - 1` | 相对成交量 |
| `V_RET` | `RET × (VOL_CHG + 1)` | 量价共振 |
| `TREND` | `close[t] / MA(close, 60) - 1` | 偏离均线程度 |

**代码位置:** `features.py`

---

## 第二步：AlphaGPT Transformer 模型

### 模型架构

```
输入: 起始 Token [0]
        ↓
┌─────────────────────────────┐
│   Token Embedding (64 dim)  │
│   + Position Embedding      │
└─────────────────────────────┘
        ↓
┌─────────────────────────────┐
│   Transformer Encoder       │
│   - 2 层                    │
│   - 4 头注意力              │
│   - 因果掩码（自回归）      │
└─────────────────────────────┘
        ↓
┌─────────────────────────────┐
│   输出层                     │
│   - Actor Head: 预测下一个 Token │
│   - Critic Head: 评估状态价值    │
└─────────────────────────────┘
        ↓
输出: Token 序列 [5, 4, 10, 1, 0, 0, 0, 0]
```

**代码位置:** `model.py`

### 词表 (Vocabulary)

| Token ID | 类型 | 名称 | 操作数 |
|----------|------|------|--------|
| 0 | 特征 | RET | - |
| 1 | 特征 | RET5 | - |
| 2 | 特征 | VOL_CHG | - |
| 3 | 特征 | V_RET | - |
| 4 | 特征 | TREND | - |
| 5 | 算子 | ADD | 2 |
| 6 | 算子 | SUB | 2 |
| 7 | 算子 | MUL | 2 |
| 8 | 算子 | DIV | 2 |
| 9 | 算子 | NEG | 1 |
| 10 | 算子 | ABS | 1 |
| 11 | 算子 | SIGN | 1 |
| 12 | 算子 | DELTA5 | 1 |
| 13 | 算子 | MA20 | 1 |
| 14 | 算子 | STD20 | 1 |
| 15 | 算子 | TS_RANK20 | 1 |

**代码位置:** `operators.py`

---

## 第三步：公式生成（Polish Notation）

模型生成的 Token 序列使用 **前缀表达式（Polish Notation）**：

```
Token 序列: [5, 4, 10, 1]
解码:
  - 5 = ADD (二元算子，需要 2 个操作数)
  - 4 = TREND (特征，返回数值)
  - 10 = ABS (一元算子，需要 1 个操作数)
  - 1 = RET5 (特征，返回数值)

公式: ADD(TREND, ABS(RET5))
数学: factor = TREND + |RET5|
```

### 执行过程（栈操作）

```python
# 逆序遍历: [1, 10, 4, 5]
stack = []

# 1 = RET5 (特征)
stack.push(RET5_values)  # stack: [RET5]

# 10 = ABS (一元算子)
x = stack.pop()          # x = RET5
result = abs(x)
stack.push(result)       # stack: [ABS(RET5)]

# 4 = TREND (特征)
stack.push(TREND_values) # stack: [TREND, ABS(RET5)]

# 5 = ADD (二元算子)
a = stack.pop()          # a = TREND
b = stack.pop()          # b = ABS(RET5)
result = a + b
stack.push(result)       # stack: [ADD(TREND, ABS(RET5))]

# 最终 factor = stack[-1]
```

**代码位置:** `miner.py` → `execute_formula()`

---

## 第四步：回测评估

### 信号 → 仓位 → 收益

```python
# 1. 因子值 → 信号 (归一化到 -1 ~ 1)
signal = tanh(factor)

# 2. 信号 → 仓位 (取符号)
position = sign(signal)  # -1, 0, +1

# 3. 计算换手率
turnover = |position[t] - position[t-1]|

# 4. 计算日收益 (扣除交易成本)
pnl = position × next_day_return - turnover × 0.0005
```

### 评估指标：Sortino Ratio

```python
# Sortino = 收益均值 / 下行波动率 × 年化因子

mean_return = pnl.mean()
downside_std = pnl[pnl < 0].std()

sortino = mean_return / downside_std × 15.87  # 年化
```

**为什么用 Sortino 而不是 Sharpe？**
- Sharpe 惩罚所有波动（包括向上的）
- Sortino 只惩罚向下波动（亏损），更符合投资者心理

**代码位置:** `backtest.py` → `evaluate()`

---

## 第五步：强化学习训练

### 策略梯度更新

```python
for 迭代 in range(400):
    # 1. 模型生成 1024 个公式（批量）
    formulas = model.generate(batch_size=1024)
    
    # 2. 评估每个公式的 Sortino
    rewards = [backtest(f) for f in formulas]
    
    # 3. 计算优势函数
    advantage = rewards - rewards.mean()
    
    # 4. 策略梯度
    loss = -sum(log_prob × advantage)
    
    # 5. 更新模型
    optimizer.step(loss)
```

### 训练目标
- **最大化** Sortino Ratio
- 模型学会生成"好"的公式

**代码位置:** `miner.py` → `train()`

---

## 算法复杂度分析

| 组件 | 复杂度 | 说明 |
|-----|--------|------|
| 公式搜索空间 | 16^8 ≈ 43 亿 | 16 种 Token，最长 8 步 |
| 每次迭代 | O(1024 × T) | 1024 个公式 × T 天回测 |
| 总训练 | O(400 × 1024 × T) | 约 40 万次公式评估 |

---

## 你的疑问解答

### Q: 基础因子很简单？

**是的，有意为之。** 原因：
1. 简单因子 + 算子组合 = 复杂因子
2. 例如 `SUB(MUL(SIGN(ADD(TREND,TREND)),TREND),RET5)` 已经很复杂
3. 可扩展：添加更多基础因子和算子即可

### Q: 如何改进？

| 方向 | 难度 | 收益 |
|-----|------|------|
| 添加更多因子（成交量分布、筹码分布） | 低 | 中 |
| 添加更多算子（条件判断、排名） | 低 | 中 |
| 多标的联合训练 | 中 | 高 |
| 加入止损逻辑 | 中 | 高 |
| 使用 PPO 替代简单策略梯度 | 中 | 中 |

---

## 代码结构总览

```
quant_engine/
├── config.py          # 配置参数
├── data_loader.py     # 数据获取 (akshare → MongoDB)
├── features.py        # 5 个基础因子计算
├── operators.py       # 11 个算子定义
├── model.py           # AlphaGPT Transformer
├── backtest.py        # 回测引擎 (Sortino)
├── miner.py           # 强化学习训练器 ← 核心
└── main.py            # 命令行入口
```
