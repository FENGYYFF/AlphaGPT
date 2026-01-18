# AlphaGPT 🚀

<p align="center">
  <b>基于 Transformer 的自动因子挖掘量化交易系统</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python" alt="Python Version">
  <img src="https://img.shields.io/badge/License-Apache%202.0-green" alt="License">
  <img src="https://img.shields.io/badge/PyTorch-2.0+-orange?logo=pytorch" alt="PyTorch">
  <img src="https://img.shields.io/badge/A股-Tushare-red" alt="A股">
</p>

---

## 📖 项目简介

AlphaGPT 是一个**自动因子挖掘**量化交易系统，使用 Transformer + 强化学习自动生成可解释的交易因子公式。

### ✨ 主要特性

- 🧠 **自动因子挖掘**：Transformer 生成"公式 token 序列"，通过强化学习优化
- 📊 **丰富的技术因子**：5 个基础因子 + 11 个算子自由组合
- ⚡ **MongoDB 数据缓存**：加速历史数据访问
- 📈 **完整回测系统**：Sortino、Sharpe、最大回撤等指标

---

## 🚀 快速开始（A股版本）

### 1. 安装依赖

```bash
# 克隆项目
git clone https://github.com/your-username/AlphaGPT.git
cd AlphaGPT
git checkout feature/astock-quant

# 安装依赖
pip install -r requirements-astock.txt
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env，填入你的 Tushare Token
```

### 3. 运行因子挖掘

```bash
# 默认标的：国债 ETF (511260.SH)
python -m quant_engine.main

# 指定标的和迭代次数
python -m quant_engine.main --ticker 000300.SH --iterations 200

# 不使用 MongoDB，使用文件缓存
python -m quant_engine.main --no-mongo
```

---

## 📁 项目结构

```
AlphaGPT/
├── quant_engine/           # A股量化引擎（核心模块）
│   ├── __init__.py
│   ├── config.py           # 配置参数
│   ├── features.py         # 特征工程（5个因子）
│   ├── operators.py        # 算子定义（11个算子）
│   ├── model.py            # AlphaGPT Transformer 模型
│   ├── miner.py            # 因子挖掘器（RL训练）
│   ├── backtest.py         # 回测引擎
│   ├── data_loader.py      # 数据加载器（Tushare + MongoDB）
│   └── main.py             # 主程序入口
│
├── times.py                # 原始单文件版本（参考）
├── requirements-astock.txt # A股版本依赖
├── .env.example            # 环境变量模板
└── LICENSE                 # Apache 2.0 许可证
```

---

## 📊 因子与算子

### 基础因子

| 因子 | 说明 |
|------|------|
| `RET` | 日收益率 |
| `RET5` | 5日收益率 |
| `VOL_CHG` | 量能变化（相对20日均量） |
| `V_RET` | 量价共振 |
| `TREND` | 趋势偏离（相对60日均线） |

### 算子

| 算子 | 说明 | 操作数 |
|------|------|--------|
| `ADD`, `SUB`, `MUL`, `DIV` | 四则运算 | 2 |
| `NEG`, `ABS`, `SIGN` | 单目运算 | 1 |
| `DELTA5` | 5日差分 | 1 |
| `MA20` | 20日加权均值 | 1 |
| `STD20` | 20日Z-Score | 1 |
| `TS_RANK20` | 20日排名 | 1 |

---

## ⚠️ 注意事项

> [!WARNING]  
> **投资有风险，入市需谨慎！** 本项目仅供学习研究使用。

> [!IMPORTANT]
> - 需要 [Tushare Pro](https://tushare.pro/) Token（免费注册）
> - MongoDB 为可选依赖，不安装则使用 Parquet 文件缓存
> - 首次运行需要下载历史数据，请耐心等待

---

## 📜 许可证

本项目采用 [Apache License 2.0](LICENSE) 许可证。
