# -*- coding: utf-8 -*-
"""任务二 · C 的两个对比基线：MLP 全连接 与 TextCNN。

与 Transformer 公平对比（总体方案 §4）：三者输入完全相同——
同一份字符 id、同样的 48 长度、同样的 32 维 Embedding、同一份初始字向量副本，
区别只在"拿到字向量之后怎样提取整句特征"。

统一接口（§2.3）：
    forward(ids: long[B,L], valid: bool[B,L]) -> logits: float[B,2]
    ids    字符 id，PAD 处为 0
    valid  True=真实字符，False=PAD；用于屏蔽 PAD 不参与池化

两个模型都把 PAD 排除在池化之外，保证补齐长度不影响结果。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

EMBED_DIM = 32     # 与 Transformer 对齐的字向量维度
NUM_CLASSES = 2


class MeanPoolMLP(nn.Module):
    """MLP 基线：字向量按有效位置取均值 → Linear(32,32) → ReLU → Linear(32,2)。

    教学点：均值池化对字序不敏感——同一组字调换顺序，句向量不变。
    这正好与自注意力（带位置编码、能分辨顺序）形成对照。
    """

    def __init__(self, vocab_size, embed_dim=EMBED_DIM, num_classes=NUM_CLASSES):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.fc1 = nn.Linear(embed_dim, embed_dim)
        self.fc2 = nn.Linear(embed_dim, num_classes)

    def forward(self, ids, valid):
        x = self.embed(ids)                       # [B,L,E]
        sent = masked_mean(x, valid)              # [B,E] 仅对有效位置求均值
        h = F.relu(self.fc1(sent))                # [B,E]
        return self.fc2(h)                        # [B,2]


class TextCNN(nn.Module):
    """TextCNN 基线：字向量 → 核宽 3/5/7 一维卷积各 16 通道（保持长度）
    → ReLU → 屏蔽 PAD 后每通道取最大值 → 拼成 48 维 → Linear(48,2)。

    教学点：卷积核直接组合相邻若干字符，捕捉"并不好""很干净"这类局部短语；
    与自注意力的"任意两字可直接关联"形成对照。
    """

    def __init__(self, vocab_size, embed_dim=EMBED_DIM, kernel_sizes=(3, 5, 7),
                 channels=16, num_classes=NUM_CLASSES):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        # padding=k//2 保持输出长度与输入一致，便于按 valid 对齐屏蔽
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, channels, kernel_size=k, padding=k // 2)
            for k in kernel_sizes
        ])
        self.fc = nn.Linear(channels * len(kernel_sizes), num_classes)

    def forward(self, ids, valid):
        x = self.embed(ids)                       # [B,L,E]
        x = x.transpose(1, 2)                      # [B,E,L] Conv1d 要求通道在前
        pad_mask = ~valid[:, None, :]              # [B,1,L] PAD 位置为 True
        feats = []
        for conv in self.convs:
            c = F.relu(conv(x))                   # [B,C,L]
            # 池化前把 PAD 中心的输出压到 -inf，避免 PAD 干扰最大值
            c = c.masked_fill(pad_mask, float("-inf"))
            pooled = c.max(dim=2).values          # [B,C] 每通道取最大
            feats.append(pooled)
        out = torch.cat(feats, dim=1)             # [B, C*len(kernels)]
        return self.fc(out)                       # [B,2]


def masked_mean(x, valid):
    """对有效位置求均值；数据入口保证每句至少一个有效字符，分母不为零。"""
    mask = valid.unsqueeze(-1).to(x.dtype)        # [B,L,1]
    summed = (x * mask).sum(dim=1)                # [B,E]
    count = mask.sum(dim=1).clamp(min=1.0)        # [B,1] 防 0
    return summed / count


def build_baseline(name, vocab_size):
    """按名字构造基线模型，供 run.py 统一调用。"""
    name = name.lower()
    if name == "mlp":
        return MeanPoolMLP(vocab_size)
    if name in ("cnn", "textcnn"):
        return TextCNN(vocab_size)
    raise ValueError(f"未知基线：{name}（可选 mlp / textcnn）")
