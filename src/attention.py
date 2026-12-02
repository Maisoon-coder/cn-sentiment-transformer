# -*- coding: utf-8 -*-
"""任务二 · B 的手写单头自注意力模块（对应总体方案 §3）。

职责：
  - 不调用 nn.MultiheadAttention，逐行手写单头缩放点积自注意力。
  - 核心 6 行计算与方案 §3 及 D 的 P9 演示代码逐行对应，便于台上对照手算讲解。
  - 严格按 valid 掩码屏蔽 PAD 键所在列，并清零 PAD 查询的输出。
  - 返回 (out, weights)，供编码器残差连接以及可视化模块绘制注意力热力图。

参数量（d_model=32，含 bias）：
  self.q / self.k / self.v / self.out 共 4 个 Linear(32, 32)：
  4 × (32 × 32 + 32) = 4,224。
"""
import math
import torch
import torch.nn as nn


class SingleHeadSelfAttention(nn.Module):
    """单头双向自注意力（dropout=0，仅需 padding mask）。"""

    def __init__(self, d_model: int = 32):
        super().__init__()
        self.d_model = d_model
        self.scale = math.sqrt(d_model)
        # Q、K、V 均由同一输入矩阵经不同可学习线性投影得到
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, valid: torch.Tensor):
        """
        参数：
            x:     float[B, L, d_model]，已叠加位置编码的字符表示
            valid: bool[B, L]，True=真实字符，False=PAD（数据入口保证每句至少 1 个有效字符）

        返回：
            out:     float[B, L, d_model]，自注意力输出（PAD 查询位置已清零）
            weights: float[B, L, L]，softmax 后的注意力权重矩阵；
                     第 i 行表示“发起查询的字符 i”对全句各个“被读取字符 j”分配的权重，
                     每个有效行之和为 1，所有 PAD 键对应列严格为 0。
        """
        # ---- 核心 6 行（与方案 §3 / PPT P9 一一对应）----
        # x 为 [B,L,32]；valid 为 [B,L]；数据入口保证每句至少一个有效字符
        q, k, v = self.q(x), self.k(x), self.v(x)                    # ① 为每个位置生成查询、键、值
        scores = (q @ k.transpose(-2, -1)) / self.scale              # ② 两两匹配并缩放，得到 [B,L,L]
        scores = scores.masked_fill(~valid[:, None, :], -torch.inf)  # ③ 屏蔽 PAD 键所在列
        weights = scores.softmax(dim=-1)                             # ④ 对每个查询的所有键做归一化
        context = weights @ v                                        # ⑤ 按每行的权重汇总全句内容
        out = self.out(context).masked_fill(~valid[:, :, None], 0)   # ⑥ 输出投影，清零 PAD 查询的输出
        return out, weights
