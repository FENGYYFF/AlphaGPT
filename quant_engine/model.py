"""
AlphaGPT 模型模块

基于 Transformer 的因子公式生成器
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import config
from .features import NUM_FEATURES
from .operators import NUM_OPS


# 词表大小 = 特征数 + 算子数
VOCAB_SIZE = NUM_FEATURES + NUM_OPS


class AlphaGPT(nn.Module):
    """
    AlphaGPT: 基于 Transformer 的因子公式生成器
    
    使用 GPT 风格的自回归生成，输出因子公式的 token 序列
    """
    
    def __init__(
        self,
        d_model: int = None,
        n_head: int = None,
        n_layer: int = None,
        max_seq_len: int = None
    ):
        super().__init__()
        
        # 使用配置默认值
        d_model = d_model or config.D_MODEL
        n_head = n_head or config.N_HEAD
        n_layer = n_layer or config.N_LAYER
        max_seq_len = max_seq_len or config.MAX_SEQ_LEN
        
        # Token 嵌入
        self.token_emb = nn.Embedding(VOCAB_SIZE, d_model)
        
        # 位置嵌入（可学习）
        self.pos_emb = nn.Parameter(torch.zeros(1, max_seq_len + 1, d_model))
        
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_head,
            dim_feedforward=d_model * 2,
            batch_first=True,
            norm_first=True,
            dropout=0.1
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=n_layer)
        
        # 输出层
        self.ln_f = nn.LayerNorm(d_model)
        self.head_actor = nn.Linear(d_model, VOCAB_SIZE)   # 策略头（生成 token）
        self.head_critic = nn.Linear(d_model, 1)          # 价值头（评估）
        
        # 初始化
        self._init_weights()
        
    def _init_weights(self):
        """Xavier 初始化"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)
        
    def forward(self, idx: torch.Tensor):
        """
        前向传播
        
        Args:
            idx: token 序列 [batch, seq_len]
            
        Returns:
            actor_logits: 下一个 token 的 logits [batch, vocab_size]
            critic_value: 状态价值估计 [batch, 1]
        """
        B, T = idx.size()
        
        # 嵌入
        x = self.token_emb(idx) + self.pos_emb[:, :T, :]
        
        # 因果注意力掩码
        mask = nn.Transformer.generate_square_subsequent_mask(T).to(idx.device)
        
        # Transformer 前向
        x = self.blocks(x, mask=mask, is_causal=True)
        x = self.ln_f(x)
        
        # 取最后一个 token 的输出
        last = x[:, -1, :]
        
        return self.head_actor(last), self.head_critic(last)
    
    def generate(self, start_token: int = 0, max_len: int = None) -> torch.Tensor:
        """
        生成公式序列（推理用）
        
        Args:
            start_token: 起始 token
            max_len: 最大长度
            
        Returns:
            生成的 token 序列
        """
        max_len = max_len or config.MAX_SEQ_LEN
        device = next(self.parameters()).device
        
        tokens = [start_token]
        inp = torch.tensor([[start_token]], device=device)
        
        for _ in range(max_len - 1):
            logits, _ = self(inp)
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1).item()
            tokens.append(next_token)
            inp = torch.cat([inp, torch.tensor([[next_token]], device=device)], dim=1)
            
        return torch.tensor(tokens, device=device)
