# -*- coding: utf-8 -*-
"""scripts/check_env.py —— 环境与可复现性自检（30 秒内跑完）。

用途：
1. 换机器 / 彩排前，先跑这个，避免"现场才发现没装 torch"；
2. 组员1 演示时可以先跑它，证明环境没问题；
3. 输出会写进 logs/env_check.txt，作为"结果可复现"的证据之一。

用法：
    .venv\\Scripts\\python.exe scripts/check_env.py
"""

from __future__ import annotations

import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from config import CFG  # noqa: E402
from utils import Timer, compute_metrics, set_seed  # noqa: E402


def main() -> int:
    CFG.ensure_dirs()
    # 先把种子和线程数设成团队方案规定的值，再打印，否则记录的是默认线程数（误导人）
    set_seed(CFG.train.seed, CFG.train.deterministic)
    lines = []

    def rec(s: str = "") -> None:
        print(s)
        lines.append(s)

    rec("=" * 62)
    rec("环境自检 / env check")
    rec("=" * 62)
    rec(f"时间        : {time.strftime('%Y-%m-%d %H:%M:%S')}")
    rec(f"Python      : {sys.version.split()[0]}  ({sys.executable})")
    rec(f"平台        : {platform.platform()}")
    rec(f"torch       : {torch.__version__}")
    rec(f"numpy       : {np.__version__}")
    rec(f"设备        : {CFG.train.device}  (cuda 可用: {torch.cuda.is_available()})")
    rec(f"torch 线程  : {torch.get_num_threads()}")
    rec("")

    # 1) 种子可复现性：这是任务书"固定随机种子"的直接证据
    set_seed(CFG.train.seed)
    a = torch.randn(4, 4)
    set_seed(CFG.train.seed)
    b = torch.randn(4, 4)
    ok_seed = torch.equal(a, b)
    rec(f"[1] 固定种子可复现 (seed={CFG.train.seed}) : {'OK' if ok_seed else 'FAIL'}")

    # 2) 矩阵乘法基准：估算单步耗时，用于判断 10 分钟预算
    x = torch.randn(64, 128)
    w = torch.randn(128, 128)
    with Timer("matmul") as t:
        for _ in range(200):
            x @ w
    rec(f"[2] 200 次 64x128 @ 128x128 : {t.elapsed * 1000:.1f} ms")

    # 3) 一次"假模型"前向，确认 autograd 链路可用
    lin = torch.nn.Sequential(torch.nn.Linear(128, 256), torch.nn.ReLU(), torch.nn.Linear(256, 2))
    with Timer("fwd+bwd") as t2:
        logits = lin(torch.randn(32, 128))
        loss = torch.nn.functional.cross_entropy(logits, torch.randint(0, 2, (32,)))
        loss.backward()
    rec(f"[3] 一次前向+反向 (batch=32) : {t2.elapsed * 1000:.1f} ms")

    # 4) 指标函数
    m = compute_metrics([0, 0, 1, 1], [0, 1, 1, 1])
    rec(f"[4] metrics 自检            : acc={m['acc']:.2f} f1={m['f1_macro']:.2f}")

    out = CFG.out_dir / "env_check.txt"
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    rec("")
    rec(f"已保存: {out}")
    return 0 if ok_seed else 1


if __name__ == "__main__":
    sys.exit(main())
