# -*- coding: utf-8 -*-
"""scripts/repro_check.py —— 复现性验证（答辩前点一下，出结论页）。

做法（不改任何参数、不手工干预）：
    1. 用当前代码与数据跑一遍完整流程 → 记录 metrics / preds / 权重的 SHA-256；
    2. 原样再跑一遍；
    3. 比对三样东西：
         · metrics.csv 的**指标列**（排除耗时列，耗时本来就会浮动）
         · preds_*.csv  —— 逐字节
         · best_*.pt    —— 逐字节（权重完全一致，这才是"可复现"的硬证据）
    4. 写 report/repro_check.md，并给出 PASS / FAIL。

为什么不能只比 metrics.csv：里面有 train_sec 之类的计时列，两次必然不同。
为什么权重逐字节一致才算过：它等价于"两次训练走的是同一条路径"，
只要有一个算子的随机性没被固定住，这里就会露出来。

跑法：
    .venv\\Scripts\\python.exe scripts\\repro_check.py
    .venv\\Scripts\\python.exe scripts\\repro_check.py --models mlp textcnn --epochs 5
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import CFG  # noqa: E402

# 这两列的数值每次运行都会变，比对时必须剔除
TIMING_COLS = {"train_sec", "avg_epoch_sec", "first_epoch_sec"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot(models: List[str]) -> Dict[str, str]:
    """记录三样产物的哈希。"""
    snap: Dict[str, str] = {}
    metrics = CFG.out_dir / "metrics.csv"
    if metrics.exists():
        snap["metrics.csv"] = sha256(metrics)
    for m in models:
        for name in (f"preds_{m}.csv", f"best_{m}.pt"):
            p = CFG.out_dir / name
            if p.exists():
                snap[name] = sha256(p)
    return snap


def metric_rows() -> List[Dict[str, str]]:
    """读 metrics.csv，剔除耗时列，返回可比较的行。"""
    path = CFG.out_dir / "metrics.csv"
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return [{k: v for k, v in r.items() if k not in TIMING_COLS} for r in rows]


def run_pipeline(models: List[str], epochs: int) -> float:
    """调 run.py 的 main（同一入口，不绕过任何逻辑），返回耗时秒。"""
    import run as run_mod

    argv = ["--models", *models, "--epochs", str(epochs)]
    t0 = time.perf_counter()
    code = run_mod.main(argv)
    elapsed = time.perf_counter() - t0
    if code != 0:
        raise SystemExit(f"run.py 返回 {code}，先修好再谈复现")
    return elapsed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="连跑两次，验证结果可复现")
    ap.add_argument("--models", nargs="+", default=["mlp", "textcnn", "transformer"])
    ap.add_argument("--epochs", type=int, default=CFG.train.epochs)
    ap.add_argument("--out", default="report/repro_check.md")
    args = ap.parse_args(argv)

    # 若 B 的 encoder 还没交，transformer 会被跳过；这里先剔掉，避免无谓报错
    models = list(args.models)
    if "transformer" in models and not (ROOT / "src" / "encoder.py").exists():
        print("[提示] src/encoder.py 还没交付，本次只验证 mlp / textcnn")
        models = [m for m in models if m != "transformer"]

    print("=" * 66)
    print(f"复现验证：连跑两次 | 模型 {models} | epochs={args.epochs} | seed={CFG.train.seed}")
    print("=" * 66)

    t1 = run_pipeline(models, args.epochs)
    snap1 = snapshot(models)
    rows1 = metric_rows()

    t2 = run_pipeline(models, args.epochs)
    snap2 = snapshot(models)
    rows2 = metric_rows()

    # ---- 比对 ----
    checks: List[Dict[str, object]] = []

    same_metrics = rows1 == rows2 and len(rows1) > 0
    checks.append(
        {
            "name": "metrics.csv 指标列（排除耗时）",
            "pass": same_metrics,
            "detail": "完全一致" if same_metrics else f"不一致：{rows1} vs {rows2}",
        }
    )

    for m in models:
        for name in (f"preds_{m}.csv", f"best_{m}.pt"):
            h1, h2 = snap1.get(name), snap2.get(name)
            if h1 is None or h2 is None:
                checks.append({"name": name, "pass": False, "detail": "产物缺失"})
            else:
                checks.append(
                    {
                        "name": name,
                        "pass": h1 == h2,
                        "detail": f"SHA-256 前 16 位 {h1[:16]}…" + ("（两次相同）" if h1 == h2 else "（两次不同！）"),
                    }
                )

    all_pass = all(c["pass"] for c in checks)

    # ---- 报告 ----
    L: List[str] = []
    add = L.append
    add("# 复现性验证报告")
    add("")
    add(f"> 生成：{datetime.now():%Y-%m-%d %H:%M}　|　脚本：`scripts/repro_check.py`")
    add(f"> 条件：同一台机器、同一份代码与数据、seed={CFG.train.seed}、最多 {args.epochs} 轮、"
        f"模型 {', '.join(models)}")
    add("")
    add(f"**结论：{'PASS —— 两次运行结果一致，可复现' if all_pass else 'FAIL —— 存在不可复现项'}**")
    add("")
    add("| 检查项 | 结果 | 详情 |")
    add("| --- | :---: | --- |")
    for c in checks:
        add(f"| `{c['name']}` | {'✅' if c['pass'] else '❌'} | {c['detail']} |")
    add("")
    add("## 两次运行耗时")
    add("")
    add("| 运行 | 墙钟秒数 |")
    add("| --- | ---: |")
    add(f"| 第 1 次 | {t1:.1f} |")
    add(f"| 第 2 次 | {t2:.1f} |")
    add("")
    add("## 指标（第 2 次运行）")
    add("")
    if rows2:
        cols = [c for c in rows2[0].keys()]
        add("| " + " | ".join(cols) + " |")
        add("| " + " | ".join("---" for _ in cols) + " |")
        for r in rows2:
            add("| " + " | ".join(str(r[c]) for c in cols) + " |")
    else:
        add("（没有 metrics.csv）")
    add("")
    add("## 口径说明")
    add("")
    add("- **为什么剔除耗时列**：`train_sec` 等受系统负载影响，两次不可能完全相同；它不是结果的一部分。")
    add("- **为什么比权重文件**：权重逐字节相同，等价于两次训练走了完全相同的数值路径，")
    add("  这是「固定随机种子 + 确定性算子」最硬的证据，比准确率相同更强。")
    add("- **本机之外的机器**：不同 CPU/线程数下浮点累加顺序可能变化，权重不一定逐字节相同；")
    add("  换机器重跑请以「指标一致」为准，并在报告里注明机器与线程数。")
    add("")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")

    print()
    for c in checks:
        print(f"  {'[PASS]' if c['pass'] else '[FAIL]'} {c['name']}")
    print(f"\n结论：{'PASS' if all_pass else 'FAIL'}　报告：{out}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
