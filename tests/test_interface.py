# -*- coding: utf-8 -*-
"""tests/test_interface.py —— B 的 Transformer 的验收尺子（现在就能跑）。

B 交 `src/encoder.py` 那天，你只需要：
    1. 把下面 `模型类` 换成他的 `from encoder import TransformerClassifier`；
    2. 再跑一遍 `pytest tests/test_interface.py -q`；
    3. 5 条全绿 = 接口过关；哪条红，就把那条的数字发给 B。

现在用 `FakeTransformer`（tests/fake_transformer.py）代替 B，先证明：
    - 方案 §3 的契约本身是自洽的；
    - D 的 train_eval 能原样训练一个"Transformer 形状"的模型。

跑法：
    .venv\\Scripts\\python.exe -m pytest tests/test_interface.py -q
"""

from __future__ import annotations

import math
import os
import sys
import types

import pytest
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, ROOT, os.path.join(ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import data as data_mod  # noqa: E402
import train_eval as T  # noqa: E402
from config import CFG  # noqa: E402
from fake_transformer import FakeTransformer  # noqa: E402

B, L, V = 4, CFG.data.max_len, 100
VALID_LENS = (48, 20, 1, 7)  # 最后一条只有 7 个字，专门验 PAD 屏蔽


def make_batch() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    ids = torch.randint(2, V, (B, L))
    valid = torch.zeros(B, L, dtype=torch.bool)
    for i, n in enumerate(VALID_LENS):
        valid[i, :n] = True
        ids[i, n:] = CFG.data.pad_id  # PAD 位的 id 必须是 0
    return ids, valid


@pytest.fixture()
def model() -> FakeTransformer:
    torch.manual_seed(42)
    return FakeTransformer(V).eval()


# --------------------------------------------------------------------------- #
# 验收第 1 条：默认返回 logits[B,2]
# --------------------------------------------------------------------------- #
def test_1_logits_shape(model):
    ids, valid = make_batch()
    logits = model(ids, valid)
    assert tuple(logits.shape) == (B, CFG.data.num_classes), logits.shape
    assert torch.isfinite(logits).all(), "输出出现 NaN/Inf，检查 mask 是否用了 -inf 之外的写法"


# --------------------------------------------------------------------------- #
# 验收第 2 条：return_attention=True 返回 (logits, attn[B,L,L])
# --------------------------------------------------------------------------- #
def test_2_return_attention(model):
    ids, valid = make_batch()
    out = model(ids, valid, return_attention=True)
    assert isinstance(out, tuple) and len(out) == 2, "必须返回 (logits, attn) 二元组"
    logits, attn = out
    assert tuple(logits.shape) == (B, 2)
    assert tuple(attn.shape) == (B, L, L), f"attn 形状应为 [{B},{L},{L}]，实际 {tuple(attn.shape)}"


# --------------------------------------------------------------------------- #
# 验收第 3 条：每个查询位置的权重和为 1（这是"权重"两个字的定义）
# --------------------------------------------------------------------------- #
def test_3_row_sums_to_one(model):
    ids, valid = make_batch()
    with torch.no_grad():
        _, attn = model(ids, valid, return_attention=True)
    sums = attn.sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5), (
        f"行和应全为 1，实际范围 [{sums.min():.4f}, {sums.max():.4f}]"
    )


# --------------------------------------------------------------------------- #
# 验收第 4 条：PAD 作为"被读取对象"（列）时权重必须为 0
# --------------------------------------------------------------------------- #
def test_4_pad_columns_are_zero(model):
    ids, valid = make_batch()
    with torch.no_grad():
        _, attn = model(ids, valid, return_attention=True)
    pad_cols = ~valid  # [B,L] True 表示该列是 PAD
    pad_mass = attn.masked_select(pad_cols[:, None, :])
    assert pad_mass.numel() > 0
    assert torch.all(pad_mass == 0), f"PAD 列上出现了非零权重：最大 {pad_mass.max():.3e}"


# --------------------------------------------------------------------------- #
# 补充：返回的权重必须真的等于"手算的公式"，而不是另算了一套
# --------------------------------------------------------------------------- #
def test_5_attention_matches_manual_formula(model):
    ids, valid = make_batch()
    with torch.no_grad():
        _, attn = model(ids, valid, return_attention=True)
        x = model.embed(ids) + model.pe[:, :L]
        q, k, v = model.Wq(x), model.Wk(x), model.Wv(x)
        scores = q @ k.transpose(-2, -1) / math.sqrt(model.d)
        scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
        manual = F.softmax(scores, dim=-1)
    assert torch.allclose(attn, manual, atol=1e-6), "权重与 hand-written 公式不一致"


# --------------------------------------------------------------------------- #
# 补充：整句全 PAD 的样本要立刻报错，而不是悄悄算出一堆 NaN
# --------------------------------------------------------------------------- #
def test_6_all_pad_raises(model):
    ids, valid = make_batch()
    valid = valid.clone()
    valid[0, :] = False
    with pytest.raises(ValueError):
        model(ids, valid)


# --------------------------------------------------------------------------- #
# 验收第 5 条：能被 D 的 train_eval 原样训练（不需要为 Transformer 改训练代码）
# --------------------------------------------------------------------------- #
def _fake_records(n_per_split=(36, 12, 12)) -> list[dict]:
    """造一份"形状正确"的小数据集：hash/text/label/split 四列，满足 C 的格式。"""
    chars = "并不好房间很干净舒服酒店服务差糟糕棒推荐"
    recs = []
    for split, n in zip(("train", "val", "test"), n_per_split):
        for i in range(n):
            text = "".join(chars[(i * 3 + k) % len(chars)] for k in range(10))
            recs.append(
                {
                    "hash": f"{split}-{i:03d}",
                    "text": text,
                    "label": i % 2,
                    "split": split,
                }
            )
    return recs


def test_7_trainable_by_train_eval(model, tmp_path, monkeypatch):
    records = _fake_records()
    stoi = {data_mod.PAD_TOKEN: 0, data_mod.UNK_TOKEN: 1}
    for ch in "并不好房间很干净舒服酒店服务差糟糕棒推荐":
        stoi.setdefault(ch, len(stoi))

    # 把 train_eval 里的模型工厂换成"假替身"，其余流程一字不改
    monkeypatch.setattr(T, "get_model", lambda name, vocab: FakeTransformer(vocab))
    # 输出目录指到临时目录，避免污染真实的 outputs/
    monkeypatch.setattr(
        T,
        "CFG",
        types.SimpleNamespace(data=CFG.data, model=CFG.model, train=CFG.train, out_dir=tmp_path),
    )

    emb_init = T.shared_embedding_init(len(stoi))
    row = T.run_model("transformer", records, stoi, emb_init, epochs=1)

    assert row["model"] == "transformer"
    assert row["n_params"] > 0
    assert 0.0 <= row["test_acc"] <= 1.0
    for name in ("best_transformer.pt", "preds_transformer.csv", "train_log_transformer.csv"):
        assert (tmp_path / name).exists(), f"缺少产物 {name}"
