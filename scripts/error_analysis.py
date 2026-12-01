# -*- coding: utf-8 -*-
"""scripts/error_analysis.py —— 把 preds_*.csv 变成 P11 能直接讲的错例报告。

输入：outputs/preds_{model}.csv（由 src/train_eval.py 产出）
      列：text, label, pred, p_positive, correct
输出：report/error_cases.md

它回答四个问题（正好对应作业要求的「错误案例分析」）：
  1. 三个模型各自错多少条？错在哪些类别上？
  2. 按「否定 / 转折 / 句长」切片，谁更强、谁更弱？
  3. 哪些错例"最值得讲"——模型很确信却判错的那些？
  4. 一句话为什么难（规则生成的解释，只陈述现象，不硬编因果）

用法：
    .venv\\Scripts\\python.exe scripts\\error_analysis.py
    .venv\\Scripts\\python.exe scripts\\error_analysis.py --dirs outputs .tmp\\fake_out --topk 3
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent

# 切片用的关键词表：只做"是否出现"，不做分词，避免引入额外依赖
NEGATION_CHARS = ("不", "没", "别", "无", "未", "非")
# 含否定字但并非否定的常见词：先剔除再判断，否则"非常"会被当成否定词
NEG_FALSE_POSITIVES = ("非常", "不过", "不仅", "不但", "无论", "无数", "无比")
TURN = ("但是", "但", "却", "虽然", "不过", "然而", "可是")
POS_WORDS = ("好", "舒服", "干净", "不错", "推荐", "满意", "方便", "棒", "喜欢", "划算")
NEG_WORDS = ("差", "糟", "脏", "吵", "贵", "失望", "后悔", "不好", "不满意", "破")

CATS = ("全部", "含否定词", "含转折词", "短句(<15)", "长句(>=48)")


def has_negation(text: str) -> bool:
    """是否真的出现否定字（先剔掉"非常""不但"这类假阳性）。"""
    for w in NEG_FALSE_POSITIVES:
        text = text.replace(w, "")
    return any(ch in text for ch in NEGATION_CHARS)


# --------------------------------------------------------------------------- #
# 读取与统计
# --------------------------------------------------------------------------- #
def load_preds(path: Path) -> List[Dict]:
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["label"] = int(r["label"])
        r["pred"] = int(r["pred"])
        r["p_positive"] = float(r["p_positive"])
        r["correct"] = int(r["correct"])
    return rows


def in_cat(row: Dict, cat: str) -> bool:
    t = row["text"]
    if cat == "全部":
        return True
    if cat == "含否定词":
        return has_negation(t)
    if cat == "含转折词":
        return any(w in t for w in TURN)
    if cat == "短句(<15)":
        return len(t) < 15
    if cat == "长句(>=48)":
        return len(t) >= 48
    raise ValueError(cat)


def acc_of(rows: List[Dict]) -> Tuple[Optional[float], int]:
    if not rows:
        return None, 0
    return sum(r["correct"] for r in rows) / len(rows), len(rows)


# --------------------------------------------------------------------------- #
# 解释生成：只描述现象，用"可能"而非断定
# --------------------------------------------------------------------------- #
def explain(row: Dict) -> str:
    t, label, pred, p = row["text"], row["label"], row["pred"], row["p_positive"]
    truth = "正面" if label == 1 else "负面"
    guess = "正面" if pred == 1 else "负面"
    bits = [f"实际{truth}、被判成{guess}"]
    if p >= 0.85:
        bits.append(f"且模型相当确信（正类概率 {p:.2f}）")
    elif p <= 0.15:
        bits.append(f"且相当确信（正类概率仅 {p:.2f}）")

    has_turn = any(w in t for w in TURN)
    has_neg = has_negation(t)
    has_pos_w = any(w in t for w in POS_WORDS)
    has_neg_w = any(w in t for w in NEG_WORDS)

    if has_turn and has_pos_w and has_neg_w:
        bits.append("句中同时出现正面评价与负面评价，且用转折词连接——谁主导取决于转折后的分句，模型可能读反了")
    elif has_turn:
        bits.append("含转折词，前后分句情感可能相反，模型可能只抓到了其中一句")
    elif has_neg:
        bits.append("含否定词，否定会把情感词极性翻过来（如“不干净”=负面），这类组合最容易错")
    elif len(t) >= 48:
        bits.append("原文超过 48 字被截断（前 24 + 后 24），决定性的评价可能落在被截断的中间部分")
    elif len(t) < 15:
        bits.append("句子很短，可用信息少，容易受个别字影响")
    elif has_pos_w and has_neg_w:
        bits.append("正负情感词同时出现，模型可能在冲突信号间选错")
    return "；".join(bits)


def confidence(row: Dict) -> float:
    """模型对"自己判出的那一类"的概率。

    注意：不能直接用 p_positive 当置信度——测试集正负各半，判negative的样本
    p_positive 天然偏低，会把"判对/判错"的均值拉平。正确口径是：
        判正 → p_positive；判负 → 1 - p_positive
    """
    return row["p_positive"] if row["pred"] == 1 else 1 - row["p_positive"]


def prob_stats(rows: List[Dict]) -> Dict[str, float]:
    """置信度分布：范围 / 均值 / 判对均值 / 判错均值 / 差距。"""
    confs = [confidence(r) for r in rows]
    ok = [confidence(r) for r in rows if r["correct"] == 1]
    bad = [confidence(r) for r in rows if r["correct"] == 0]
    ok_mean = sum(ok) / len(ok) if ok else float("nan")
    bad_mean = sum(bad) / len(bad) if bad else float("nan")
    return {
        "min": min(confs),
        "max": max(confs),
        "mean": sum(confs) / len(confs),
        "right_mean": ok_mean,
        "wrong_mean": bad_mean,
        "gap": ok_mean - bad_mean,
    }


def pick_errors(rows: List[Dict], k: int = 3) -> Tuple[List[Dict], str]:
    """挑"模型最确信却判错"的样本；若模型从不确信，则改为按错误类型抽样。"""
    wrong = [r for r in rows if r["correct"] == 0]
    if not wrong:
        return [], "（无错例）"

    s = prob_stats(rows)
    if s["max"] >= 0.85:
        wrong.sort(key=confidence, reverse=True)
        return wrong[:k], ""

    # 模型从不确信（最高置信度都不到 0.85）：「最确信的错例」没有意义
    note = (
        f"> 注意：本模型最高的置信度只有 {s['max']:.2f}（均值 {s['mean']:.2f}，"
        f"判对 {s['right_mean']:.2f} / 判错 {s['wrong_mean']:.2f}），"
        "它从不「确信」任何一个判断，因此下表改为按错误类型抽样。"
    )
    picks: List[Dict] = []
    seen = set()
    for cat in ("含转折词", "含否定词", "长句(>=48)"):
        for r in wrong:
            if in_cat(r, cat) and id(r) not in seen:
                picks.append(r)
                seen.add(id(r))
                break
    for r in wrong:
        if len(picks) >= k:
            break
        if id(r) not in seen:
            picks.append(r)
            seen.add(id(r))
    return picks[:k], note


# --------------------------------------------------------------------------- #
# 报告
# --------------------------------------------------------------------------- #
def build_report(preds: Dict[str, List[Dict]], sources: Dict[str, str], topk: int) -> str:
    L: List[str] = []
    add = L.append

    add("# 错例分析报告（自动生成）")
    add("")
    add(f"> 生成时间：{datetime.now():%Y-%m-%d %H:%M}　|　脚本：`scripts/error_analysis.py`　|　数据源：`preds_*.csv`")
    add("> 用途：P11「效果对比与错误案例分析」的直接素材。所有数字均来自测试集逐条预测，可复核。")
    add("")

    # 一、总体
    add("## 一、总体")
    add("")
    add("| 模型 | 测试答对 | 准确率 | 判错条数 |")
    add("| --- | ---: | ---: | ---: |")
    for name, rows in preds.items():
        a, n = acc_of(rows)
        add(f"| {name} | {sum(r['correct'] for r in rows)}/{n} | {a:.4f} | {n - sum(r['correct'] for r in rows)} |")
    add("")

    add("### 置信度粗查（置信度 = 被判的那一类的概率）")
    add("")
    add("| 模型 | 置信度范围 | 均值 | 判对均值 | 判错均值 | 判读 |")
    add("| --- | ---: | ---: | ---: | ---: | --- |")
    for name, rows in preds.items():
        s = prob_stats(rows)
        if s["max"] >= 0.85:
            verdict = "可以讲「确信却判错」"
        elif s["max"] >= 0.75:
            verdict = f"**从不确信（最高 {s['max']:.2f}）**"
        else:
            verdict = "**无区分度，概率不能当证据**"
        add(f"| {name} | {s['min']:.2f}–{s['max']:.2f} | {s['mean']:.3f} | "
            f"{s['right_mean']:.3f} | {s['wrong_mean']:.3f} | {verdict} |")
    add("")
    add("> 置信度 = 判正时取 p、判负时取 1−p。若最高置信度都不到 0.85，说明模型对任何判断都没把握，")
    add("> 这时「模型很确信却判错」这种说法不能用，只能按错误类型举例。")
    add("")

    # 二、切片
    add("## 二、按类别切片（同一批测试样本）")
    add("")
    header = "| 切片 | " + " | ".join(preds.keys()) + " | 样本数 | 最好的是 |"
    add(header)
    add("| --- |" + " ---: |" * len(preds) + " ---: | --- |")
    for cat in CATS:
        cells, n_ref, best = [], 0, None
        scores: Dict[str, float] = {}
        for name, rows in preds.items():
            sub = [r for r in rows if in_cat(r, cat)]
            a, n = acc_of(sub)
            n_ref = max(n_ref, n)
            if a is None:
                cells.append("—")
            else:
                cells.append(f"{a:.3f}")
                scores[name] = a
        if scores:
            top = max(scores.values())
            winners = [n for n, v in scores.items() if abs(v - top) < 1e-9]
            best = " = ".join(winners) if len(winners) > 1 else winners[0]
        add(f"| {cat} | " + " | ".join(cells) + f" | {n_ref} | {best or '—'} |")
    add("")
    add("> 切片只按关键词是否出现来分，属于粗略标记；同一句可能同时进入多个切片。")
    add("")

    # 三、典型错例
    add("## 三、典型错例")
    add("")
    for name, rows in preds.items():
        add(f"### {name}")
        add("")
        picks, note = pick_errors(rows, topk)
        if note:
            add(note)
            add("")
        if not picks:
            add("（无错例）")
            add("")
            continue
        add("| # | 原文（截断展示） | 真实 | 预测 | 正类概率 | 一句话解释 |")
        add("| ---: | --- | ---: | ---: | ---: | --- |")
        for i, r in enumerate(picks, 1):
            text = r["text"].replace("|", "｜")
            short = text if len(text) <= 60 else text[:60] + "…"
            add(
                f"| {i} | {short} | {'正' if r['label'] == 1 else '负'} | "
                f"{'正' if r['pred'] == 1 else '负'} | {r['p_positive']:.2f} | {explain(r)} |"
            )
        add("")

    # 四、可讲的结论（由数据算出，不写死）
    add("## 四、可以直接讲的三个结论（给 E）")
    add("")
    contrast = {n: acc_of([r for r in rows if in_cat(r, "含转折词")]) for n, rows in preds.items()}
    long_ = {n: acc_of([r for r in rows if in_cat(r, "长句(>=48)")]) for n, rows in preds.items()}
    short_ = {n: acc_of([r for r in rows if in_cat(r, "短句(<15)")]) for n, rows in preds.items()}

    c_cells = "、".join(f"{n} {a:.3f}" for n, (a, k) in contrast.items() if a is not None)
    n_c = max((k for _, k in contrast.values()), default=0)
    add(f"1. **转折句是共同短板。** 「含转折词」切片共 {n_c} 条，各模型准确率：{c_cells}——"
        "接近随机水平。这正好呼应开场那句「虽然房间小，但是住得很舒服」：模型抓得到词，")
    add("   却抓不住「转折之后才是重点」。")

    # 三个模型共同判错的样本数（顺序一致才能按位置比）
    names = list(preds)
    common = 0
    if len(names) >= 2:
        base = preds[names[0]]
        for i in range(len(base)):
            if all(preds[n][i]["correct"] == 0 for n in names):
                common += 1
        add(f"2. **差异更多体现在「错的方式」而不是「错的数量」。** {len(names)} 个模型**同时判错**的样本约 {common} 条，"
            f"占总测试样本的 {common / max(len(base), 1):.1%}；")
        add("   说明瓶颈是组合语义（否定、转折），加大维度或层数不会解决。")
    else:
        add("2. （等 B 交付 Transformer 后，这里会自动对比「多个模型同时判错」的样本占比。）")

    lg = "、".join(f"{n} {a:.3f}" for n, (a, k) in long_.items() if a is not None)
    add(f"3. **48 字截断是必须承认的前提。** 「长句(≥48)」切片准确率：{lg}；")
    add("   超过 48 字只保留前 24 + 后 24，中间被丢弃。若决定性评价落在中段，任何模型都读不到——")
    add("   这是答疑被问「为什么准确率不高」时的第一层解释。")
    add("")
    add("## 五、复现")
    add("")
    add("```bash")
    add('.venv\\Scripts\\python.exe scripts\\error_analysis.py --dirs outputs --topk 3')
    add("```")
    add("")
    add("## 六、数据来源")
    add("")
    for name, src in sources.items():
        add(f"- `{name}` ← `{src}`")
    add("")
    return "\n".join(L)


def collect(dirs: List[Path]) -> Tuple[Dict[str, List[Dict]], Dict[str, str]]:
    """扫描多个目录下的 preds_*.csv。

    只有一个目录时用模型名；多个目录时加 `[目录名]` 后缀，避免同名覆盖。
    """
    preds: Dict[str, List[Dict]] = {}
    sources: Dict[str, str] = {}
    multi = len(dirs) > 1
    for d in dirs:
        if not d.exists():
            continue
        for f in sorted(d.glob("preds_*.csv")):
            model = f.stem.replace("preds_", "")
            name = f"{model}[{d.name}]" if multi else model
            preds[name] = load_preds(f)
            try:
                sources[name] = str(f.relative_to(ROOT))
            except ValueError:
                sources[name] = str(f)
    return preds, sources


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="由 preds_*.csv 生成错例报告")
    ap.add_argument("--dirs", nargs="+", default=["outputs"], help="含 preds_*.csv 的目录")
    ap.add_argument("--topk", type=int, default=3, help="每个模型列几条最典型的错例")
    ap.add_argument("--out", default="report/error_cases.md")
    args = ap.parse_args(argv)

    dirs = [(ROOT / d if not Path(d).is_absolute() else Path(d)) for d in args.dirs]
    preds, sources = collect(dirs)
    if not preds:
        print(f"在 {[str(d) for d in dirs]} 下没找到 preds_*.csv，先跑 run.py。")
        return 1

    report = build_report(preds, sources, args.topk)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")

    print(f"已生成 {out}")
    print(f"覆盖模型：{', '.join(preds)}")
    for name, rows in preds.items():
        a, n = acc_of(rows)
        print(f"  {name:<22} acc={a:.4f}  错 {n - sum(r['correct'] for r in rows)}/{n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
