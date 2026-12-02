# -*- coding: utf-8 -*-
"""任务二 · B 的 Transformer 单层编码器与情感二分类模型（对应总体方案 §2.3、§3）。

完整路径（§3）：
    字符 ID [B, L]
      → 32 维 Embedding (padding_idx=0) + 固定正弦位置编码（0 参数）
      → 1 层、1 头双向编码器（Self-Attention → 残差+LayerNorm → FFN 32→64→32 → 残差+LayerNorm）
      → 按 valid 对有效位置取均值（无需 CLS）
      → Linear(32, 2) → 两类 logits [B, 2]

统一接口（与 C 的 baselines.py 对齐，供 D 的 train_eval.py 无缝调用）：
    logits = model(ids, valid)                                # -> float[B, 2]
    logits, weights = model(ids, valid, return_attention=True) # -> (float[B, 2], float[B, L, L])

参数量核算（含 bias，d_model=32, ffn_dim=64, num_classes=2）：
    - Embedding:    32 * V
    - Attention:    4 * (32 * 32 + 32) = 4,224
    - FFN:          (32 * 64 + 64) + (64 * 32 + 32) = 4,192
    - 2×LayerNorm:  2 * (32 + 32) = 128
    - Classifier:   32 * 2 + 2 = 66
    - SinusoidalPE: 0（固定缓冲区，不参与训练）
    总计 = 32 * V + 8,610（当 V=1736 时为 64,162 ≤ 72,610）。
"""
import math
import torch
import torch.nn as nn

from attention import SingleHeadSelfAttention

EMBED_DIM = 32
FFN_DIM = 64
MAX_LEN = 48
NUM_CLASSES = 2


class SinusoidalPositionalEncoding(nn.Module):
    """固定正弦/余弦位置编码（不引入任何可训练参数）。

    让相同字符出现在句子不同位置时拥有不同的输入表示。
    """

    def __init__(self, d_model: int = EMBED_DIM, max_len: int = MAX_LEN):
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # 注册为非训练 buffer，随模型保存/加载，但 requires_grad=False（参数量为 0）
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :]


class PositionwiseFFN(nn.Module):
    """逐位置前馈网络：32 → 64 → 32，中间 ReLU，dropout=0。"""

    def __init__(self, d_model: int = EMBED_DIM, ffn_dim: int = FFN_DIM):
        super().__init__()
        self.fc1 = nn.Linear(d_model, ffn_dim)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(ffn_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class TransformerEncoderLayer(nn.Module):
    """单层、单头双向 Transformer 编码器层（Post-LN，dropout=0）。

    结构（§3）：
        out, weights = attn(x, valid)
        h = LayerNorm(x + out)
        z = LayerNorm(h + FFN(h))
    """

    def __init__(self, d_model: int = EMBED_DIM, ffn_dim: int = FFN_DIM):
        super().__init__()
        self.attn = SingleHeadSelfAttention(d_model=d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = PositionwiseFFN(d_model=d_model, ffn_dim=ffn_dim)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, valid: torch.Tensor):
        out, weights = self.attn(x, valid)
        h = self.norm1(x + out)
        z = self.norm2(h + self.ffn(h))
        return z, weights


def masked_mean(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """按 valid 对有效位置求均值，得到整句向量 [B, d_model]。"""
    mask = valid.unsqueeze(-1).to(x.dtype)     # [B, L, 1]
    summed = (x * mask).sum(dim=1)             # [B, d_model]
    count = mask.sum(dim=1).clamp(min=1.0)     # [B, 1] 防除零
    return summed / count


class TransformerClassifier(nn.Module):
    """基于单层单头 Transformer 编码器的情感二分类模型。"""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = EMBED_DIM,
        ffn_dim: int = FFN_DIM,
        max_len: int = MAX_LEN,
        num_classes: int = NUM_CLASSES,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.ffn_dim = ffn_dim
        self.max_len = max_len
        self.num_classes = num_classes

        # 属性名与 C 的 baselines.py 保持一致（self.embed），便于 D 复制同一份初始字向量
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_enc = SinusoidalPositionalEncoding(d_model=embed_dim, max_len=max_len)
        self.encoder = TransformerEncoderLayer(d_model=embed_dim, ffn_dim=ffn_dim)
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(
        self,
        ids: torch.Tensor,
        valid: torch.Tensor,
        return_attention: bool = False,
    ):
        """
        参数：
            ids:              long[B, L]，字符 ID，右侧补 PAD=0
            valid:            bool[B, L]，True=真实字符，False=PAD
            return_attention: 是否同时返回注意力权重矩阵 A[B, L, L]

        返回：
            默认返回 logits: float[B, 2]（训练时直接接 CrossEntropyLoss）；
            当 return_attention=True 时返回 (logits, weights)。
        """
        x = self.embed(ids)                      # [B, L, 32]
        x = self.pos_enc(x)                      # [B, L, 32] 叠加固定正弦位置编码
        z, weights = self.encoder(x, valid)      # z: [B, L, 32], weights: [B, L, L]
        sent = masked_mean(z, valid)             # [B, 32] 对有效位置取均值
        logits = self.fc(sent)                   # [B, 2]
        if return_attention:
            return logits, weights
        return logits


def build_transformer(
    vocab_size: int,
    embed_dim: int = EMBED_DIM,
    ffn_dim: int = FFN_DIM,
    max_len: int = MAX_LEN,
    num_classes: int = NUM_CLASSES,
) -> TransformerClassifier:
    """工厂函数，与 C 的 build_baseline 风格一致，供 D 的 run.py 调用。"""
    return TransformerClassifier(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        ffn_dim=ffn_dim,
        max_len=max_len,
        num_classes=num_classes,
    )
