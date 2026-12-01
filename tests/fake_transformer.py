# -*- coding: utf-8 -*-
"""tests/fake_transformer.py —— B 的 Transformer 的"假替身"，用于接口预验收。

它**不是**交付物，也不上台。存在的唯一目的：在 B 的 `src/encoder.py` 到位之前，
先把方案 §3 的接口钉死，让 D 的训练循环和断言可以现在就写、现在就跑。

它严格遵守团队方案 §3 的约定：
    forward(ids[B,L], valid[B,L]) -> logits[B,2]
    forward(..., return_attention=True) -> (logits[B,2], attn[B,L,L])
    attn 为 softmax 后的权重：有效行和为 1，PAD 列为 0

实现要点与 B 应完全一致（32 维 / 1 层 / 1 头 / FFN 64 / 正弦位置编码 / 残差 + LN / 有效位均值池化）。
B 交代码后，只要把 `FakeTransformer` 换成他的 `TransformerClassifier`，
本文件的断言原样可用来验收他。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_encoding(max_len: int, d: int) -> torch.Tensor:
    """固定正弦位置编码，返回 [1, max_len, d]；无可学习参数。"""
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)  # [L,1]
    i = torch.arange(0, d, 2, dtype=torch.float32)                # [d/2]
    div = torch.exp(-math.log(10000.0) * i / d)                   # [d/2]
    pe = torch.zeros(max_len, d)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)[:, : d // 2]  # d 为奇数时自动对齐
    return pe.unsqueeze(0)


class FakeTransformer(nn.Module):
    """与方案 §3 一致的极简 Transformer 编码器（1 层、1 头）。"""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 32,
        ffn_dim: int = 64,
        max_len: int = 48,
        num_classes: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d = embed_dim
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # ① 三个投影：Q 找什么、K 匹配依据、V 携带内容
        self.Wq = nn.Linear(embed_dim, embed_dim)
        self.Wk = nn.Linear(embed_dim, embed_dim)
        self.Wv = nn.Linear(embed_dim, embed_dim)
        self.out = nn.Linear(embed_dim, embed_dim)  # ⑥ 输出投影

        # 编码器：残差 + LayerNorm + 前馈
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim), nn.ReLU(), nn.Linear(ffn_dim, embed_dim)
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        self.drop = nn.Dropout(dropout)

        self.register_buffer("pe", sinusoidal_encoding(max_len, embed_dim), persistent=False)

    def forward(self, ids: torch.Tensor, valid: torch.Tensor, return_attention: bool = False):
        if not bool(valid.any(dim=1).all()):
            raise ValueError("存在整句都是 PAD 的样本，数据入口应保证每句至少一个有效字符")

        L = ids.size(1)
        x = self.embed(ids) + self.pe[:, :L]                      # 字向量 + 位置编码
        q, k, v = self.Wq(x), self.Wk(x), self.Wv(x)              # ① 三个投影

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d)  # ② 两两匹配 + 缩放
        # ③ 屏蔽 PAD **键**（列）：PAD 不能作为被读取的对象
        scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
        weights = F.softmax(scores, dim=-1)                       # ④ 每个查询在所有键上归一化
        context = torch.matmul(weights, v)                        # ⑤ 按权重汇总全句内容

        out = self.out(context).masked_fill(~valid[:, :, None], 0.0)  # ⑥ 清零 PAD 查询的输出
        h = self.norm1(x + out)
        z = self.norm2(h + self.ffn(h))

        mask = valid.unsqueeze(-1).to(z.dtype)                    # 只对有效字求均值
        pooled = (z * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        logits = self.head(pooled)

        if return_attention:
            return logits, weights
        return logits
