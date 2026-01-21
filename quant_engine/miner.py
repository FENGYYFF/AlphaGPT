"""
因子挖掘器模块

使用强化学习训练 AlphaGPT 模型，自动生成因子公式
"""
import torch
import torch.nn.functional as F
from torch.distributions import Categorical
from tqdm import tqdm
from typing import Optional, List, Dict
import json
from loguru import logger

from .config import config
from .model import AlphaGPT, VOCAB_SIZE
from .features import NUM_FEATURES, FEATURE_NAMES, compute_features, compute_target_returns
from .operators import OPS_CONFIG, NUM_OPS, OP_NAMES
from .backtest import Backtest
from .data_loader import DataLoader


# 构建词表
VOCAB = FEATURE_NAMES + OP_NAMES

# 算子函数和操作数映射
OP_FUNC_MAP = {i + NUM_FEATURES: cfg[1] for i, cfg in enumerate(OPS_CONFIG)}
OP_ARITY_MAP = {i + NUM_FEATURES: cfg[2] for i, cfg in enumerate(OPS_CONFIG)}


class DeepQuantMiner:
    """
    深度量化因子挖掘器
    
    使用强化学习训练 AlphaGPT 模型，自动生成并优化因子公式
    """
    
    def __init__(self, ticker: str = None, use_mongo: bool = True):
        """
        Args:
            ticker: 股票/ETF 代码
            use_mongo: 是否使用 MongoDB 缓存
        """
        # 数据加载
        self.loader = DataLoader(ticker=ticker, use_mongo=use_mongo)
        
        # 模型
        self.model = AlphaGPT().to(config.DEVICE)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=3e-4,
            weight_decay=1e-5
        )
        
        # 回测引擎
        self.backtest = Backtest()
        
        # 训练状态
        self.best_sortino = -10.0
        self.best_formula_tokens: Optional[List[int]] = None
        self.training_history = []
        
        # 数据（训练时填充）
        self.feat_tensor = None
        self.target_ret = None
        self.raw_data = None
        self.split_idx = None
        
    def prepare_data(self):
        """加载并准备训练数据"""
        logger.info("📊 加载数据...")
        
        df = self.loader.load()
        
        # 计算特征
        self.feat_tensor, self.raw_data = compute_features(df)
        
        # 计算目标收益
        self.target_ret = compute_target_returns(self.raw_data)
        
        # 训练/测试分割点
        self.split_idx = int(len(df) * config.TRAIN_SPLIT_RATIO)
        
        logger.info(f"✅ 数据准备完成: {self.feat_tensor.shape}")
        
    def get_action_mask(self, open_slots: torch.Tensor, step: int) -> torch.Tensor:
        """
        生成动作掩码，确保生成合法的 Polish Notation 公式
        
        Args:
            open_slots: 待填充的操作数槽位数
            step: 当前生成步骤
            
        Returns:
            mask: 合法动作的掩码
        """
        B = open_slots.shape[0]
        mask = torch.full((B, VOCAB_SIZE), float('-inf'), device=config.DEVICE)
        remaining_steps = config.MAX_SEQ_LEN - step
        
        # 已完成的样本：填充第一个特征
        done_mask = (open_slots == 0)
        mask[done_mask, 0] = 0.0
        
        # 活跃样本
        active_mask = ~done_mask
        
        # 如果剩余步数不够填坑，必须选特征
        must_pick_feat = (open_slots >= remaining_steps)
        
        mask[active_mask, :NUM_FEATURES] = 0.0  # 特征总是可选
        
        can_pick_op_mask = active_mask & (~must_pick_feat)
        if can_pick_op_mask.any():
            mask[can_pick_op_mask, NUM_FEATURES:] = 0.0  # 算子可选
            
        return mask
    
    def execute_formula(self, tokens: List[int]) -> Optional[torch.Tensor]:
        """
        执行因子公式（逆波兰表达式）
        
        Args:
            tokens: token 序列
            
        Returns:
            因子值张量，如果无效返回 None
        """
        stack = []
        
        try:
            for t in reversed(tokens):
                if t < NUM_FEATURES:
                    # 特征：压入栈
                    stack.append(self.feat_tensor[:, t])
                else:
                    # 算子：弹出操作数，计算，压回结果
                    arity = OP_ARITY_MAP[t]
                    if len(stack) < arity:
                        return None
                    
                    args = [stack.pop() for _ in range(arity)]
                    func = OP_FUNC_MAP[t]
                    
                    if arity == 3:
                        res = func(args[0], args[1], args[2])
                    elif arity == 2:
                        res = func(args[0], args[1])
                    else:
                        res = func(args[0])
                    
                    # 处理 NaN
                    if torch.isnan(res).any():
                        res = torch.nan_to_num(res)
                        
                    stack.append(res)
            
            if len(stack) >= 1:
                final = stack[-1]
                # 过滤常数因子
                if final.std() < 1e-4:
                    return None
                return final
                
        except Exception as e:
            return None
            
        return None
    
    def decode_formula(self, tokens: List[int] = None) -> str:
        """
        将 token 序列解码为可读的公式字符串
        
        Args:
            tokens: token 序列（默认使用最佳公式）
            
        Returns:
            公式字符串
        """
        if tokens is None:
            tokens = self.best_formula_tokens
        if tokens is None:
            return "N/A"
        
        stream = list(tokens)
        
        def _parse():
            if not stream:
                return ""
            t = stream.pop(0)
            if t < NUM_FEATURES:
                return VOCAB[t]
            args = [_parse() for _ in range(OP_ARITY_MAP[t])]
            return f"{VOCAB[t]}({','.join(args)})"
        
        try:
            return _parse()
        except:
            return "Invalid"
    
    def train(self, iterations: int = None, show_progress: bool = True):
        """
        训练因子挖掘模型
        
        Args:
            iterations: 训练迭代次数
            show_progress: 是否显示进度条
        """
        iterations = iterations or config.TRAIN_ITERATIONS
        
        # 准备数据
        if self.feat_tensor is None:
            self.prepare_data()
        
        logger.info(f"🚀 开始因子挖掘训练... MAX_LEN={config.MAX_SEQ_LEN}")
        
        pbar = tqdm(range(iterations), disable=not show_progress)
        
        for step in pbar:
            # ============ 1. 生成公式序列 ============
            B = config.BATCH_SIZE
            open_slots = torch.ones(B, dtype=torch.long, device=config.DEVICE)
            log_probs = []
            tokens = []
            curr_inp = torch.zeros((B, 1), dtype=torch.long, device=config.DEVICE)
            
            for gen_step in range(config.MAX_SEQ_LEN):
                logits, _ = self.model(curr_inp)
                mask = self.get_action_mask(open_slots, gen_step)
                dist = Categorical(logits=logits + mask)
                action = dist.sample()
                
                log_probs.append(dist.log_prob(action))
                tokens.append(action)
                curr_inp = torch.cat([curr_inp, action.unsqueeze(1)], dim=1)
                
                # 更新 open_slots
                is_op = action >= NUM_FEATURES
                delta = torch.full((B,), -1, device=config.DEVICE)
                
                arity_tens = torch.zeros(VOCAB_SIZE, dtype=torch.long, device=config.DEVICE)
                for k, v in OP_ARITY_MAP.items():
                    arity_tens[k] = v
                    
                op_delta = arity_tens[action] - 1
                delta = torch.where(is_op, op_delta, delta)
                delta[open_slots == 0] = 0
                open_slots += delta
            
            seqs = torch.stack(tokens, dim=1)
            
            # ============ 2. 评估公式 ============
            with torch.no_grad():
                rewards = torch.full((B,), -1.0, device=config.DEVICE)
                
                for i in range(B):
                    factor = self.execute_formula(seqs[i].cpu().tolist())
                    if factor is not None:
                        score, _ = self.backtest.evaluate(
                            factor,
                            self.target_ret,
                            self.split_idx
                        )
                        rewards[i] = score
                        
                        # 更新最佳公式
                        if score.item() > self.best_sortino:
                            self.best_sortino = score.item()
                            self.best_formula_tokens = seqs[i].cpu().tolist()
                            tqdm.write(
                                f"[!] 新纪录: Sortino {score:.2f} | "
                                f"公式 {self.decode_formula(self.best_formula_tokens)}"
                            )
            
            # ============ 3. 策略梯度更新 ============
            adv = rewards - rewards.mean()
            loss = -(torch.stack(log_probs, 1).sum(1) * adv).mean()
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # 记录历史
            self.training_history.append({
                'step': step,
                'avg_reward': rewards.mean().item(),
                'best_sortino': self.best_sortino
            })
            
            # 更新进度条
            valid_count = (rewards > -1).sum().item()
            pbar.set_postfix({
                'Valid': f"{valid_count/B:.1%}",
                'BestSortino': f"{self.best_sortino:.2f}"
            })
        
        logger.success(f"✅ 训练完成! 最佳 Sortino: {self.best_sortino:.4f}")
        logger.info(f"   最佳公式: {self.decode_formula()}")
        
    def save_best_formula(self, path: str = "best_formula.json"):
        """保存最佳公式"""
        if self.best_formula_tokens is None:
            logger.warning("无最佳公式可保存")
            return
            
        result = {
            'tokens': self.best_formula_tokens,
            'formula': self.decode_formula(),
            'sortino': self.best_sortino,
            'ticker': self.loader.ticker
        }
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
            
        logger.info(f"最佳公式已保存到: {path}")
        
    def evaluate_oos(self) -> Dict:
        """
        样本外评估（Out-of-Sample）
        
        Returns:
            回测报告字典
        """
        if self.best_formula_tokens is None:
            logger.warning("无公式可评估")
            return {}
        
        factor = self.execute_formula(self.best_formula_tokens)
        if factor is None:
            logger.error("公式执行失败")
            return {}
        
        report = self.backtest.full_report(
            factor,
            self.target_ret,
            self.loader.dates,
            self.split_idx
        )
        
        return report
    
    def close(self):
        """清理资源"""
        self.loader.close()
