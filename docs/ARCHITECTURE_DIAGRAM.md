# AlphaGPT 架构图解

这个图展示了 `quant_engine` 文件夹中各文件的相互关系，以及它们是否"有用"。

## 1. 核心链路 (Multi-Factor Trader)

这是你目前正在运行的链路。

```mermaid
graph TD
    %% Entry Point
    MFT[multi_factor_trader.py<br>(主入口)] -->|调用| FP[factor_pool.py<br>(因子池管理)]
    MFT -->|调用| RO[rolling_optimizer.py<br>(滚动优化)]
    MFT -->|调用| BV[backtest_vectorized.py<br>(快速回测)]
    MFT -->|调用| REP[report.py<br>(报告生成)]
    MFT -->|获取数据| DATA[data.py / data_loader.py]

    %% Factor Mining Subsystem
    FP -->|调用| MN[miner.py<br>(AI 挖掘核心)]
    MN -->|使用| OP[operators.py<br>(算子定义)]
    MN -->|使用| FT[features.py<br>(特征计算)]
    MN -->|使用| MDL[model.py<br>(RL 模型)]
    MN -->|使用| BT[backtest.py<br>(旧版/训练用回测)]
    
    %% Optimizer
    RO -->|依赖| FO[factor_optimizer.py<br>(静态优化器)]

    style MFT fill:#f9f,stroke:#333
    style MN fill:#bbf,stroke:#333
```

## 2. 文件用途清单

| 文件名 | 状态 | 用途 |
| :--- | :--- | :--- |
| **multi_factor_trader.py** | ✅ **主程序** | 你运行的入口，指挥各部门工作。 |
| **miner.py** | ✅ **核心** | 负责"发明"公式的 AI 大脑。 |
| **factor_pool.py** | ✅ **核心** | 相当于"人力资源部"，管理挖出来的因子。 |
| **backtest_vectorized.py** | ✅ **核心 (新)** | FinLab 风格的极速回测引擎。 |
| **data.py** | ✅ **核心 (新)** | 简化的数据接口。 |
| **report.py** | ✅ **核心** | 负责画图、生成 HTML。 |
| `operators.py` / `features.py` | ✅ **基础** | 积木块（加减乘除、均线等）。 |
| `factor_optimizer.py` | ✅ **组件** | 负责计算权重的数学模块。 |
| `model.py` | ✅ **组件** | 生成公式的神经网络模型。 |
| `backtest.py` | ⚠️ **仅内部用** | 旧版回测，目前仅 `miner` 内部训练用（因为它支持梯度）。 |
| `position_manager.py` | ⚠️ **已废弃** | 被 `backtest_vectorized` 取代，暂时保留以防报错。 |
| `multi_agent.py` | ❌ **无关** | 另一套系统（LLM 对话分析），本次任务未用到。 |
| `orchestrator.py` | ❌ **无关** | 另一套系统的调度器。 |
| `main.py` | ❌ **旧入口** | 可能是早期的启动脚本，现在用得少了。 |

## 3. 结论

1.  **大部分都有用**：它们各司其职，有的负责挖掘，有的负责交易，有的负责数据。
2.  **相互引用**：是的，它们是一个紧密的整体（如上图所示）。
3.  **Entrance**：对于"多因子挖掘和交易"这个任务，`multi_factor_trader.py` 就是绝对的 **Main (主入口)**。
