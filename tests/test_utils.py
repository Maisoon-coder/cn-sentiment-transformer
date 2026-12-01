# -*- coding: utf-8 -*-
"""S1 验收测试：底座（种子/指标/计时/参数量）必须可靠，且参数与团队方案一致。

跑法：
    .venv\\Scripts\\python.exe -m pytest tests/test_utils.py -q
"""

import os
import sys
import time

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CFG, MODEL_NAMES  # noqa: E402
from utils import (  # noqa: E402
    Timer,
    compute_metrics,
    count_parameters,
    describe_model,
    set_seed,
)


def test_set_seed_reproducible():
    set_seed(42)
    a = torch.randn(5)
    set_seed(42)
    b = torch.randn(5)
    assert torch.equal(a, b), "同一 seed 两次采样必须逐位一致"


def test_set_seed_differs():
    set_seed(42)
    a = torch.randn(5)
    set_seed(7)
    b = torch.randn(5)
    assert not torch.equal(a, b), "不同 seed 应该产生不同采样"


def test_metrics_perfect():
    m = compute_metrics([0, 1, 0, 1], [0, 1, 0, 1])
    assert m["acc"] == 1.0
    assert m["f1_macro"] == 1.0
    assert m["confusion_matrix"] == [[2, 0], [0, 2]]


def test_metrics_known_case():
    # 真实: 0 0 1 1 ；预测: 0 1 1 1 → 错 1 条 → acc=0.75
    m = compute_metrics([0, 0, 1, 1], [0, 1, 1, 1])
    assert m["acc"] == pytest.approx(0.75)
    assert m["confusion_matrix"] == [[1, 1], [0, 2]]
    assert m["per_class"][1]["recall"] == pytest.approx(1.0)
    assert m["per_class"][0]["recall"] == pytest.approx(0.5)


def test_metrics_empty_raises():
    with pytest.raises(ValueError):
        compute_metrics([], [])


def test_timer():
    with Timer("t") as t:
        time.sleep(0.03)
    assert t.elapsed >= 0.03


def test_count_parameters():
    model = nn.Linear(10, 2)  # 10*2 + 2 = 22
    assert count_parameters(model) == 22
    assert "22" in describe_model(model, "linear")


# --------------------------- 与团队方案对齐的口径 --------------------------- #
def test_config_matches_team_plan():
    assert CFG.data.max_len == 48
    assert CFG.data.max_vocab == 1998
    assert (CFG.data.n_train, CFG.data.n_val, CFG.data.n_test) == (960, 120, 120)
    assert CFG.model.embed_dim == 32
    assert CFG.model.num_layers == 1
    assert CFG.model.num_heads == 1
    assert CFG.model.ffn_dim == 64
    assert CFG.model.dropout == 0.0
    assert CFG.train.epochs == 5
    assert CFG.train.seed == 42
    assert MODEL_NAMES == ("mlp", "textcnn", "transformer")


def test_param_budget():
    """PPT P5 的参数核算：32V + 8610 ≤ 72,610。"""
    total = 32 * CFG.model.vocab_size + 8610
    assert total <= 72610, f"参数量 {total} 超出团队方案口径"
