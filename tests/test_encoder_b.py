# -*- coding: utf-8 -*-
"""tests/test_encoder_b.py —— 用 D 的尺子验收 B 的 Transformer（不依赖 B 自己的自测）。

B 的 `selftest_B.py` 是他自己写的；这里独立再验一遍，重点只有两件事：
    1. 方案 §2.3 / §3 的接口契约是否逐条满足（D 的训练循环能不能一视同仁地吃下它）；
    2. 它能不能被 `train_eval.run_model` 原样训练并落盘（这是"接入成功"的唯一证据）。

另外加两条只有 D 会关心、但很容易被忽略的检查：
    - 参数量必须正好是 32V + 8,610（PPT P5 要引用这个数）；
    - PAD 不影响结果、换字序会改变结果（说明它真的用了位置与组合信息）。

跑法：
    .venv\\Scripts\\python.exe -m pytest tests/test_encoder_b.py -q
"""

from __future__ import annotations

import math
import os
import sys
import types

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, ROOT, os.path.join(ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import data as data_mod  # noqa: E402
import train_eval as T  # noqa: E402
from config import CFG  # noqa: E402

pytest.importorskip("encoder", reason="B 的 src/encoder.py 尚未交付")
from encoder import TransformerClassifier  # noqa: E402

B, L = 4, CFG.data.max_len
VALID_LENS = (48, 20, 1, 7)
V = 1736  # 与 vocab.json 的真实大小一致，用于参数量核对


def make_batch(vocab_size: int = 100):
    torch.manual_seed(0)
    ids = torch.randint(2, vocab_size, (B, L))
    valid = torch.zeros(B, L, dtype=torch.bool)
    for i, n in enumerate(VALID_LENS):
        valid[i, :n] = True
        ids[i, n:] = CFG.data.pad_id
    return ids, valid


@pytest.fixture()
def model() -> TransformerClassifier:
    torch.manual_seed(42)
    m = TransformerClassifier(vocab_size=V)
    m.eval()
    return m


# ------------------------- 接口契约（5 条） ------------------------- #
def test_logits_shape_and_finite(model):
    ids, valid = make_batch(V)
    logits = model(ids, valid)
    assert tuple(logits.shape) == (B, 2), logits.shape
    assert torch.isfinite(logits).all()


def test_return_attention_shapes(model):
    ids, valid = make_batch(V)
    out = model(ids, valid, return_attention=True)
    assert isinstance(out, tuple) and len(out) == 2, "必须返回 (logits, attn)"
    logits, attn = out
    assert tuple(logits.shape) == (B, 2)
    assert tuple(attn.shape) == (B, L, L), attn.shape


def test_row_sums_to_one(model):
    ids, valid = make_batch(V)
    with torch.no_grad():
        _, attn = model(ids, valid, return_attention=True)
    sums = attn.sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5), (
        f"有效行权重和应为 1，实际 [{sums.min():.5f}, {sums.max():.5f}]"
    )


def test_pad_columns_are_zero(model):
    ids, valid = make_batch(V)
    with torch.no_grad():
        _, attn = model(ids, valid, return_attention=True)
    pad_mass = attn.masked_select((~valid)[:, None, :])
    assert pad_mass.numel() > 0
    assert torch.all(pad_mass == 0), f"PAD 列出现非零权重 {pad_mass.max():.3e}"


def test_attention_matches_manual_formula(model):
    """用 B 的模块属性手算一遍，确认返回的权重就是 softmax(QKᵀ/√32)。"""
    ids, valid = make_batch(V)
    with torch.no_grad():
        _, attn = model(ids, valid, return_attention=True)
        x = model.pos_enc(model.embed(ids))
        a = model.encoder.attn
        q, k = a.q(x), a.k(x)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(a.d_model)
        scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
        manual = torch.softmax(scores, dim=-1)
    assert torch.allclose(attn, manual, atol=1e-6)


# ------------------------- D 关心的工程性检查 ------------------------- #
def test_param_budget_matches_ppt():
    """PPT P5 的核算：32V + 8,610。V=1736 → 64,162。"""
    m = TransformerClassifier(vocab_size=V)
    n = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert n == 32 * V + 8610, f"实际 {n:,}，PPT 口径 {32 * V + 8610:,}"
    assert n == 64162


def test_pad_invariance_and_order_sensitivity(model):
    """去掉尾部 PAD 结果不变；调换字序结果改变。"""
    torch.manual_seed(0)
    ids = torch.randint(2, V, (1, 12))
    valid = torch.ones(1, 12, dtype=torch.bool)
    pad = torch.zeros(1, L - 12, dtype=torch.long)
    valid_pad = torch.zeros(1, L - 12, dtype=torch.bool)

    with torch.no_grad():
        short = model(ids, valid)
        padded = model(torch.cat([ids, pad], 1), torch.cat([valid, valid_pad], 1))
        perm = torch.tensor([[11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0]])
        shuffled = model(ids[:, perm], valid)

    assert torch.allclose(short, padded, atol=1e-5), "PAD 不应影响结果"
    assert not torch.allclose(short, shuffled, atol=1e-4), "换字序后结果应变（否则没用位置信息）"


def test_trainable_by_train_eval(tmp_path, monkeypatch):
    """最关键的一条：能被 D 的 train_eval 原样训练并落盘。"""
    records = []
    chars = "并不好房间很干净舒服酒店服务差糟糕棒推荐"
    for split, n in zip(("train", "val", "test"), (36, 12, 12)):
        for i in range(n):
            text = "".join(chars[(i * 3 + k) % len(chars)] for k in range(10))
            records.append({"hash": f"{split}-{i:03d}", "text": text, "label": i % 2, "split": split})

    stoi = {data_mod.PAD_TOKEN: 0, data_mod.UNK_TOKEN: 1}
    for ch in chars:
        stoi.setdefault(ch, len(stoi))

    monkeypatch.setattr(
        T,
        "CFG",
        types.SimpleNamespace(
            data=CFG.data,
            model=CFG.model,
            train=CFG.train,
            out_dir=tmp_path,
            ensure_dirs=lambda: tmp_path.mkdir(parents=True, exist_ok=True),
        ),
    )
    emb_init = T.shared_embedding_init(len(stoi))
    row = T.run_model("transformer", records, stoi, emb_init, epochs=1)

    assert row["model"] == "transformer"
    assert 0.0 <= row["test_acc"] <= 1.0
    for name in ("best_transformer.pt", "preds_transformer.csv", "train_log_transformer.csv"):
        assert (tmp_path / name).exists(), f"缺少产物 {name}"
