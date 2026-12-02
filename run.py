# -*- coding: utf-8 -*-
"""run.py —— 一条命令跑完全流程（D 的入口）。

团队方案 §6 约定：

    python run.py                 # 预处理 → 三模型训练/验证/测试 → 结果表
    python run.py --models mlp textcnn    # 只跑两个基线（B 未交付时）
    python run.py --demo          # 已有权重时：重放三句预测 + 热力图（给 E 录屏用）
    python run.py --quick         # 只跑 1 轮，用于通链路自检

本文件只做调度：建目录、固定种子、写运行快照（outputs/run.json）、调用 src/train_eval.py。
不写模型、不写数据、不写训练细节——那些分别在 B、C、D 的模块里，改一处不会牵动别处。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from config import CFG, MODEL_NAMES  # noqa: E402
from utils import now_str, save_json, set_seed  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="三模型情感分类：训练 / 测试 / 出图")
    p.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=list(MODEL_NAMES))
    p.add_argument("--epochs", type=int, default=CFG.train.epochs, help="轮数上限（方案定 5）")
    p.add_argument("--quick", action="store_true", help="只跑 1 轮，通链路自检")
    p.add_argument("--demo", action="store_true", help="用已保存权重重放三句预测与热力图")
    return p.parse_args(argv)


def record_run(args: argparse.Namespace, extra: dict | None = None) -> Path:
    """把本次运行的配置快照写进 outputs/run.json（可追溯的最小证据）。"""
    import platform

    import numpy as np
    import torch

    payload = {
        "timestamp": now_str(),
        "argv": sys.argv,
        "args": vars(args),
        "config": CFG.to_dict(),
        "env": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cpu_threads": torch.get_num_threads(),
        },
    }
    if extra:
        payload.update(extra)
    out = CFG.out_dir / "run.json"
    save_json(payload, out)
    return out


def demo() -> int:
    """--demo：只加载权重、不训练。给 E 录屏 / 现场演示用。

    B 的可视化入口是 `visualize.run_demo(weights_path=..., vocab_path=..., examples_path=..., out_dir=...)`，
    返回三句的预测、正类概率、焦点行 Top-2 与诊断结果，并写出三张 PNG。
    """
    try:
        from visualize import run_demo  # B 的模块
    except ModuleNotFoundError:
        print("[未就绪] B 的 src/visualize.py 还没到，--demo 暂时不可用。")
        return 0

    weights = CFG.out_dir / "best_transformer.pt"
    if not weights.exists():
        print(f"[缺少权重] 未找到 {weights}，请先跑一次 `run.py` 训练（约 25 秒）。")
        return 0

    payload = run_demo(
        weights_path=weights,
        vocab_path=CFG.data.vocab_path,
        examples_path=CFG.data.examples_path,
        out_dir=CFG.out_dir,
    )
    print(f"\n三张热力图已写入 {CFG.out_dir}（attn_pos/neg/turn.png）")
    return 0 if payload else 1


def main(argv=None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()
    CFG.ensure_dirs()
    set_seed(CFG.train.seed, CFG.train.deterministic)

    print("=" * 66)
    print("三模型情感分类 | seed =", CFG.train.seed, "| demo =", args.demo)
    print(f"数据: max_len={CFG.data.max_len} 词表≤{CFG.data.max_vocab + 2} "
          f"划分={CFG.data.n_train}/{CFG.data.n_val}/{CFG.data.n_test}")
    print(f"模型: d={CFG.model.embed_dim} layers={CFG.model.num_layers} "
          f"heads={CFG.model.num_heads} ffn={CFG.model.ffn_dim} dropout={CFG.model.dropout}")
    print(f"验收: 首轮三模型合计 ≤{CFG.train.first_round_budget_sec}s, "
          f"全流程 ≤{CFG.train.time_budget_sec}s")
    print("=" * 66)

    run_json = record_run(args)
    print(f"[记录] 运行配置 -> {run_json}")

    if args.demo:
        return demo()

    epochs = 1 if args.quick else args.epochs
    from train_eval import main as train_main  # 延迟导入：--demo 时不需要训

    code = train_main(args.models, epochs)
    print(f"\n[run.py] 总耗时 {time.perf_counter() - t0:.1f}s")
    return code


if __name__ == "__main__":
    sys.exit(main())
