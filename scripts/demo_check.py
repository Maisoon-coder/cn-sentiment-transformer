# -*- coding: utf-8 -*-
"""scripts/demo_check.py —— 三条演示句的泄漏检查 + 现有模型预测。

为什么 D 要做这件事：
  1. **泄漏检查**：若 A 的三句出现在训练集里，B 画出的热力图和 E 揭晓的预测都不可信
     （模型"背过答案"，注意力图上会看到对整句的均匀关注）。必须在出图前查清。
  2. **提前预测**：开场投票的"揭晓"环节要能对上台下的反应。如果模型判错了，
     E 需要有心理准备、也要准备一句话解释——这比现场翻车好。

输入：data/examples.csv（A）、data/splits.csv（C）、outputs/best_*.pt（D）
输出：report/demo_sentences_check.md

跑法：
    .venv\\Scripts\\python.exe scripts\\demo_check.py
"""

from __future__ import annotations

import csv
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

import data as dm  # noqa: E402
from config import CFG  # noqa: E402
from train_eval import get_model  # noqa: E402
from utils import load_checkpoint  # noqa: E402


def load_examples() -> list[dict]:
    path = ROOT / "data" / "examples.csv"
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_splits() -> list[dict]:
    path = ROOT / "data" / "splits.csv"
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def check_leakage(examples: list[dict], splits: list[dict]) -> list[dict]:
    """三个层次查泄漏：完全一致 / 作为子串出现在某条评论里 / 截断后一致。"""
    texts = [(r["split"], r["text"]) for r in splits]
    report = []
    for ex in examples:
        t = dm.normalize(ex["text_norm"])
        exact = [s for s, x in texts if x == t]
        contains = [s for s, x in texts if t in x and x != t]
        truncated = [s for s, x in texts if dm.truncate(x) == t and x != t]
        report.append(
            {
                "id": ex["id"],
                "text": t,
                "exact": exact,
                "contains": contains,
                "truncated": truncated,
            }
        )
    return report


@torch.no_grad()
def predict(model, text: str, stoi: dict) -> tuple[int, float]:
    ids, valid = dm.encode(dm.truncate(dm.normalize(text)), stoi)
    x = torch.tensor([ids], dtype=torch.long)
    v = torch.tensor([valid], dtype=torch.bool)
    logits = model(x, v)
    prob = torch.softmax(logits, dim=-1)[0, 1].item()
    return int(logits.argmax(-1).item()), prob


def main() -> int:
    examples = load_examples()
    splits = load_splits()
    # 用正式 splits 重建词表（与训练时同一份流程）
    records, stoi, _ = dm.prepare(write=False)

    leaks = check_leakage(examples, splits)

    # 找可用的权重
    ckpt_paths = {m: CFG.out_dir / f"best_{m}.pt" for m in ("mlp", "textcnn", "transformer")}
    usable = [m for m, p in ckpt_paths.items() if p.exists()]

    results: dict[str, list[dict]] = {}
    for m in usable:
        model = get_model(m, len(stoi))
        load_checkpoint(model, ckpt_paths[m])  # 兼容 model_state_dict / state_dict / model_state
        model.eval()
        rows = []
        for ex in examples:
            pred, prob = predict(model, ex["text_norm"], stoi)
            rows.append(
                {
                    "id": ex["id"],
                    "expected": int(ex["expected_label"]),
                    "pred": pred,
                    "prob": prob,
                    "ok": int(pred) == int(ex["expected_label"]),
                }
            )
        results[m] = rows

    # ---------------- 写报告 ----------------
    L: list[str] = []
    add = L.append
    add("# 三条演示句：泄漏检查与实测预测")
    add("")
    add(f"> 生成：{datetime.now():%Y-%m-%d %H:%M}　|　脚本：`scripts/demo_check.py`")
    add("> 数据：`data/examples.csv`（A） + `data/splits.csv`（C） + `outputs/best_*.pt`（D）")
    add("")

    add("## 一、泄漏检查")
    add("")
    add("| 句 id | 送入模型的文本 | 与某条样本完全一致 | 作为子串出现在其他评论中 | 截断后一致 |")
    add("| --- | --- | --- | --- | --- |")
    for r in leaks:
        f = lambda xs: "**有：" + "、".join(xs) + "**" if xs else "无"
        add(f"| {r['id']} | {r['text']} | {f(r['exact'])} | {f(r['contains'])} | {f(r['truncated'])} |")
    add("")

    any_exact = any(r["exact"] or r["truncated"] for r in leaks)
    any_contains = any(r["contains"] for r in leaks)
    if any_exact:
        add("**结论：存在直接泄漏。** 这三句不能用于热力图演示——模型是在「背答案」，画出来的注意力没有说服力。")
        add("处理方式：把命中的句子从 `examples.csv` 换掉，或把它从训练集里剔除后重训（成本较高）。")
    elif any_contains:
        add("**结论：无完全一致的泄漏，但有句子作为片段出现在训练评论中。**")
        add("影响：模型可能在训练时见过这几个字，热力图的可信度略打折，但不算「背答案」。")
        add("建议：E 讲图时不要声称「模型从没见过这句」，改说「这是一句典型表达」。")
    else:
        add("**结论：三句均未出现在训练/验证/测试集中（含子串与截断后比对），可以放心用于热力图与开场揭晓。**")
    add("")

    add("## 二、实测预测（当前已训练的权重）")
    add("")
    if not usable:
        add("（`outputs/` 下没有可用权重，先跑 `run.py`。）")
    else:
        head = "| 句 id | 人工预期 | " + " | ".join(f"{m} 预测 / p" for m in usable) + " |"
        add(head)
        add("| --- | --- | " + " | ".join("---" for _ in usable) + " |")
        for i, ex in enumerate(examples):
            cells = []
            for m in usable:
                r = results[m][i]
                mark = "✅" if r["ok"] else "❌"
                cells.append(f"{mark} {'正' if r['pred'] == 1 else '负'} / {r['prob']:.2f}")
            exp = "正" if int(ex["expected_label"]) == 1 else "负"
            add(f"| {ex['id']} | {exp} | " + " | ".join(cells) + " |")
        add("")
        total = {m: sum(r["ok"] for r in results[m]) for m in usable}
        add("命中：" + "，".join(f"{m} {total[m]}/{len(examples)}" for m in usable))
        add("")
        # 逐句提示
        add("### 逐句提示（给 E 的开场/揭晓）")
        add("")
        for i, ex in enumerate(examples):
            exp = int(ex["expected_label"])
            idx = [m for m in usable if results[m][i]["ok"]]
            bad = [m for m in usable if not results[m][i]["ok"]]
            if not bad:
                add(f"- **{ex['id']}**（预期{'正' if exp == 1 else '负'}）：现有模型都判对。揭晓时说"
                    f"「{'两个' if len(usable) == 2 else ''}模型都判{'正' if exp == 1 else '负'}，和大家的判断一致」。")
            elif not idx:
                add(f"- **{ex['id']}**（预期{'正' if exp == 1 else '负'}）：**现有模型全判错**——"
                    f"{ex['expected_note']}。这正好可以做「揭晓反转」：连模型都没读懂，"
                    "顺势引出下面的注意力热力图来解释它到底在看什么。")
            else:
                add(f"- **{ex['id']}**（预期{'正' if exp == 1 else '负'}）：{'、'.join(idx)} 判对，"
                    f"{'、'.join(bad)} 判错。揭晓时可按模型分别说，差异本身就是「三种特征提取方式不同」的证据。")
        add("")

    add("## 三、给 B 的提醒")
    add("")
    add("- 画热力图时用 `text_norm` 列（NFKC 后全角逗号变半角），`focus_row` 是 1-based 的字符序号；")
    add("- 若第一节出现「作为子串出现」，请在图注里注明「句子为常见表达，可能出现在训练评论中」，不要过度解读。")
    add("")

    out = ROOT / "report" / "demo_sentences_check.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"已生成 {out}")
    print(f"可用权重：{', '.join(usable) if usable else '无'}")
    for r in leaks:
        tag = "泄漏!" if (r["exact"] or r["truncated"]) else ("子串命中" if r["contains"] else "干净")
        print(f"  {r['id']:<5} {tag}")
    for m in usable:
        print(f"  {m:<12} 命中 {sum(x['ok'] for x in results[m])}/{len(examples)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
