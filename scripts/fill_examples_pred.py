# -*- coding: utf-8 -*-
"""scripts/fill_examples_pred.py —— 把三条演示句的实测预测写回 examples.csv。

为什么由 D 来做：A 的 examples.csv 留了 6 列「待E填」（pred_label / p_pos /
top1_col / top1_w / top2_col / top2_w）。这些值必须来自**训练好的模型**，
让 E 手抄既慢又容易抄错；脚本填则保证与热力图上的数字完全一致。

约定（README §5.1）：
  - 用 text_norm 列编码（NFKC 后全角标点变半角）；
  - 坐标「序号＋字符」，序号从 1 开始（与 focus_row / watch_cols 一致）；
  - Top-1 / Top-2 取的是**焦点行**（focus_row）里权重最大的两列。

跑法：
    .venv\\Scripts\\python.exe scripts\\fill_examples_pred.py
    .venv\\Scripts\\python.exe scripts\\fill_examples_pred.py --check   # 只核对，不写回
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

import data as dm  # noqa: E402
from config import CFG  # noqa: E402
from utils import load_checkpoint  # noqa: E402

COLUMNS = ["id", "text", "text_norm", "expected_label", "focus_char", "focus_row",
           "n_chars", "watch_cols", "expected_note", "pred_label", "p_pos",
           "top1_col", "top1_w", "top2_col", "top2_w", "reading_note"]


def load_model():
    from encoder import TransformerClassifier

    _, stoi, _ = dm.prepare(write=False)  # 与训练时同一套清洗/划分/词表
    model = TransformerClassifier(vocab_size=len(stoi))
    ckpt = CFG.out_dir / "best_transformer.pt"
    if not ckpt.exists():
        raise SystemExit(f"缺少权重 {ckpt}，先跑 run.py")
    payload = load_checkpoint(model, ckpt)
    model.eval()
    return model, stoi, payload


@torch.no_grad()
def predict_one(model, stoi, text_norm: str, focus_row: int) -> Tuple[int, float, List[float], str]:
    ids, valid = dm.encode(dm.truncate(dm.normalize(text_norm)), stoi)
    x = torch.tensor([ids], dtype=torch.long)
    v = torch.tensor([valid], dtype=torch.bool)
    logits, attn = model(x, v, return_attention=True)
    prob = torch.softmax(logits, dim=-1)[0, 1].item()
    pred = int(logits.argmax(-1).item())
    chars = dm.truncate(dm.normalize(text_norm))
    n = len(chars)
    row = attn[0][focus_row - 1][:n]
    return pred, prob, row.tolist(), chars


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="把实测预测写回 examples.csv")
    ap.add_argument("--check", action="store_true", help="只核对不写回")
    args = ap.parse_args(argv)

    model, stoi, payload = load_model()
    path = CFG.data.examples_path
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    for r in rows:
        focus_row = int(r["focus_row"])
        pred, prob, row_weights, chars = predict_one(model, stoi, r["text_norm"], focus_row)
        order = sorted(range(len(row_weights)), key=lambda j: -row_weights[j])
        t1, t2 = order[0], order[1]
        new = {
            "pred_label": str(pred),
            "p_pos": f"{prob:.4f}",
            "top1_col": f"{t1 + 1}{chars[t1]}",
            "top1_w": f"{row_weights[t1]:.4f}",
            "top2_col": f"{t2 + 1}{chars[t2]}",
            "top2_w": f"{row_weights[t2]:.4f}",
        }
        changed = {k: (r.get(k), v) for k, v in new.items() if r.get(k) != v}
        r.update(new)
        print(f"[{r['id']}] 预测={'正' if pred == 1 else '负'} P(正)={prob:.4f} "
              f"Top1={new['top1_col']}({new['top1_w']}) Top2={new['top2_col']}({new['top2_w']})")
        for k, (old, v) in changed.items():
            print(f"    {k}: {old!r} -> {v!r}")

    if args.check:
        print("\n[--check] 未写回文件")
        return 0

    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\n已写回 {path}（权重来自 {payload.get('epoch', '?')} 轮，seed={CFG.train.seed}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
