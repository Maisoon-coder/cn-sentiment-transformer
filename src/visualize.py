# -*- coding: utf-8 -*-
"""任务二 · B 的注意力热力图绘制与诊断模块（对应总体方案 §5、§6）。

职责：
  1. 加载验证集最佳 Transformer 权重（默认 outputs/best_transformer.pt），
     设为 eval() 并关闭梯度，对 data/examples.csv 三条演示句前向推理。
  2. 按全组约定（README §5.1）：
     - 坐标从 1 开始，格式为“序号+字符”（如 9服、6净、13服）；
     - 标点保持 NFKC 后的半角形态（如转折句第 6 列为 6,）；
     - 演示句以 examples.csv 的 text_norm 列为准。
  3. 自动执行 §5 诊断检查：PAD 列严格为 0、有效行和约为 1、轴向与字符对齐。
  4. 用中文字体、同一色图（YlOrRd）和三图公共色标 [0, global_max] 绘制三张独立热力图，
     输出 outputs/attn_pos.png、outputs/attn_neg.png、outputs/attn_turn.png。
  5. 同步对 §5 要求的转折对照句“虽然住得很舒服，但是房间太小了。”做补充观察并打印结果。

用法：
  - 作为模块供 D 的 run.py / run.py --demo 调用：
        from visualize import run_demo
        results = run_demo(weights_path="outputs/best_transformer.pt")
  - 独立命令行运行：
        python src/visualize.py --weights outputs/best_transformer.pt
        python src/visualize.py --mock   # 仅在等待 D 权重前的自测出图（输出到 outputs/preview/）
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch

_SRC_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _SRC_DIR.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import data  # noqa: E402
from encoder import TransformerClassifier  # noqa: E402

DEFAULT_EXAMPLES = _ROOT_DIR / "data" / "examples.csv"
DEFAULT_VOCAB = _ROOT_DIR / "data" / "vocab.json"
DEFAULT_WEIGHTS = _ROOT_DIR / "outputs" / "best_transformer.pt"
DEFAULT_OUT_DIR = _ROOT_DIR / "outputs"

# §5 指定的转折补充对照句（仅打印补充观察，不画第四张图）
SUPPLEMENT_TURN_TEXT = "虽然住得很舒服，但是房间太小了。"

LABEL_TEXT = {0: "负向", 1: "正向"}


def _configure_chinese_font() -> None:
    """配置 Windows/通用中文字体，避免投影时汉字变成方框。"""
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "PingFang SC",
        "SimSun",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def load_vocab(vocab_path: Path = DEFAULT_VOCAB) -> Dict[str, int]:
    with open(vocab_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_examples(examples_path: Path = DEFAULT_EXAMPLES) -> List[dict]:
    """读取 examples.csv，优先使用 text_norm 列（README §5.1 约定 ③）。"""
    rows = []
    with open(examples_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            text_raw = (row.get("text") or "").strip()
            text_norm = (row.get("text_norm") or "").strip()
            if not text_norm:
                text_norm = data.normalize(text_raw)
            rows.append({
                "id": row["id"].strip(),
                "text": text_raw,
                "text_norm": text_norm,
                "expected_label": int(row["expected_label"]),
                "focus_char": (row.get("focus_char") or "").strip(),
                "focus_row": int(row["focus_row"]),  # 1-indexed
                "watch_cols_raw": (row.get("watch_cols") or "").strip(),
            })
    return rows


def _parse_watch_cols(watch_cols_raw: str) -> List[Tuple[str, int]]:
    """解析如 '舒(8);很(7)' 或 '小(5);舒(12);逗号(6);但(7)' 为 [(标签, 1起列号), ...]。"""
    items = []
    for part in watch_cols_raw.split(";"):
        part = part.strip()
        if not part:
            continue
        m = re.match(r"^(.+?)\((\d+)\)$", part)
        if m:
            items.append((m.group(1), int(m.group(2))))
    return items


def load_transformer_weights(
    vocab_size: int,
    weights_path: Path = DEFAULT_WEIGHTS,
    embed_dim: int = 32,
    ffn_dim: int = 64,
    max_len: int = data.MAX_LEN,
) -> TransformerClassifier:
    """加载 D 保存的最佳 Transformer 权重（兼容裸 state_dict 或字典封装）。"""
    weights_path = Path(weights_path)
    if not weights_path.exists():
        raise FileNotFoundError(
            f"未找到 Transformer 最佳权重：{weights_path}。"
            "请先运行完整训练（py -3.10 run.py）生成 outputs/best_transformer.pt。"
        )
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break
    model = TransformerClassifier(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        ffn_dim=ffn_dim,
        max_len=max_len,
    )
    model.load_state_dict(ckpt)
    model.eval()
    return model


def _encode_texts(texts_norm: List[str], stoi: Dict[str, int]) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    ids_list, valid_list, lengths = [], [], []
    for t in texts_norm:
        clipped = data.truncate(t)
        ids, valid = data.encode(clipped, stoi)
        ids_list.append(ids)
        valid_list.append(valid)
        lengths.append(len(clipped))
    return (
        torch.tensor(ids_list, dtype=torch.long),
        torch.tensor(valid_list, dtype=torch.bool),
        lengths,
    )


def diagnose_attention(weights: torch.Tensor, valid: torch.Tensor) -> dict:
    """按 §5 检查：PAD 列为 0、有效行和约为 1。"""
    pad_mask = ~valid
    if pad_mask.any():
        pad_cols = weights[valid][:, pad_mask]
        max_pad_col = float(pad_cols.abs().max().item()) if pad_cols.numel() > 0 else 0.0
    else:
        max_pad_col = 0.0
    valid_row_sums = weights[valid].sum(dim=-1)
    max_row_sum_err = float((valid_row_sums - 1.0).abs().max().item())
    return {
        "max_pad_col": max_pad_col,
        "max_row_sum_err": max_row_sum_err,
        "pad_ok": max_pad_col <= 1e-6,
        "row_sum_ok": max_row_sum_err <= 1e-5,
    }


def _plot_single_heatmap(
    attn_np: np.ndarray,
    info: dict,
    vmax: float,
    out_path: Path,
    is_mock: bool = False,
) -> None:
    """绘制单张带中文坐标、公共色标与焦点行标注的注意力热力图。"""
    _configure_chinese_font()
    chars = list(info["text_norm"])
    n = len(chars)
    labels = [f"{i + 1}{ch}" for i, ch in enumerate(chars)]
    focus_idx = info["focus_row"] - 1  # 转为 0 起索引

    # 根据字数微调画布比例，确保投影下汉字与数字清晰可读
    fig_w = max(8.8, 0.52 * n + 4.0)
    fig_h = max(6.2, 0.48 * n + 1.8)
    fig, (ax, ax_info) = plt.subplots(
        1, 2,
        figsize=(fig_w, fig_h),
        gridspec_kw={"width_ratios": [1.35, 0.78]},
    )

    im = ax.imshow(attn_np, cmap="YlOrRd", vmin=0.0, vmax=vmax, aspect="equal")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("注意力权重（三图公共色标）", fontsize=10)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, fontsize=10, rotation=45, ha="right")
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("被读取字符 j（Key，序号从 1 起）", fontsize=11, labelpad=6)
    ax.set_ylabel("发起查询字符 i（Query，序号从 1 起）", fontsize=11, labelpad=6)

    # 在每个格子内标出 2 位小数，自动切换黑白字保证对比度
    cell_font = 8.5 if n <= 10 else 7.2
    for i in range(n):
        for j in range(n):
            val = float(attn_np[i, j])
            txt_color = "white" if val > vmax * 0.58 else "#1a1a1a"
            ax.text(
                j, i, f"{val:.2f}",
                ha="center", va="center",
                color=txt_color, fontsize=cell_font,
                fontweight="bold" if i == focus_idx else "normal",
            )

    # 用醒目边框标出方案指定的关注行（focus_row）
    rect = Rectangle(
        (-0.5, focus_idx - 0.5), n, 1,
        fill=False, edgecolor="#1d4ed8", linewidth=2.2, linestyle="-",
    )
    ax.add_patch(rect)

    mock_tag = " [未训练自测权重]" if is_mock else ""
    ax.set_title(
        f"注意力热力图 · {info['id']}（n={n}，均匀基准 1/n={1.0 / n:.3f}）{mock_tag}",
        fontsize=12.5, fontweight="bold", pad=10,
    )

    # 右侧信息栏：预测结果、概率、焦点行 Top-2 与对照列
    ax_info.axis("off")
    exp_str = LABEL_TEXT[info["expected_label"]]
    pred_str = LABEL_TEXT[info["pred_label"]]
    match_mark = "一致" if info["expected_label"] == info["pred_label"] else "不一致"

    watch_lines = []
    for w_name, w_col, w_val in info["watch_weights"]:
        rel = "高于" if w_val > 1.0 / n else "低于"
        watch_lines.append(f"  · {w_col}{w_name}: {w_val:.3f}（{rel}均值）")
    watch_block = "\n".join(watch_lines) if watch_lines else "  · 无"

    diag = info["diagnostics"]
    diag_str = "通过" if (diag["pad_ok"] and diag["row_sum_ok"]) else "异常"

    lines = [
        f"【样例】{info['id']}",
        f"入模句：{info['text_norm']}",
        f"有效长度：n = {n}（已裁去 PAD）",
        "",
        f"人工预期：{exp_str}",
        f"模型预测：{pred_str}（与预期{match_mark}）",
        f"正类概率：P(正) = {info['p_pos']:.4f}",
        "",
        f"【蓝框关注行】{info['focus_row']}{info['focus_char']}",
        f"  Top-1：{info['top1_col']}  ({info['top1_w']:.3f})",
        f"  Top-2：{info['top2_col']}  ({info['top2_w']:.3f})",
        f"  均匀基准：1/{n} = {1.0 / n:.3f}",
        "",
        "【方案指定对照列】",
        watch_block,
        "",
        f"【诊断】{diag_str}",
        f"  PAD 列最大权重：{diag['max_pad_col']:.1e}",
        f"  有效行和误差：{diag['max_row_sum_err']:.1e}",
        f"  三图公共上限：vmax = {vmax:.3f}",
    ]
    ax_info.text(
        0.02, 0.96, "\n".join(lines),
        va="top", ha="left", fontsize=9.8, linespacing=1.45,
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8fafc", edgecolor="#cbd5e1"),
        transform=ax_info.transAxes,
    )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def generate_heatmaps(
    model: TransformerClassifier,
    stoi: Dict[str, int],
    examples_path: Path = DEFAULT_EXAMPLES,
    out_dir: Path = DEFAULT_OUT_DIR,
    is_mock: bool = False,
    print_summary: bool = True,
) -> dict:
    """对三条演示句执行推理、诊断，并用公共色标生成三张 PNG 热力图。"""
    model.eval()
    examples = load_examples(Path(examples_path))
    texts_norm = [ex["text_norm"] for ex in examples]
    ids, valid, lengths = _encode_texts(texts_norm, stoi)

    logits, weights = model(ids, valid, return_attention=True)
    probs = torch.softmax(logits, dim=-1)

    cropped_list = []
    results = []
    for idx, ex in enumerate(examples):
        n = lengths[idx]
        w_full = weights[idx]     # [L, L]
        v_full = valid[idx]       # [L]
        diag = diagnose_attention(w_full, v_full)

        # 核对 focus_row 与 focus_char（1-indexed）
        focus_idx = ex["focus_row"] - 1
        actual_ch = ex["text_norm"][focus_idx]
        if ex["focus_char"] and actual_ch != ex["focus_char"]:
            raise ValueError(
                f"样例 {ex['id']} 第 {ex['focus_row']} 字为 '{actual_ch}'，"
                f"与 examples.csv 记录的 '{ex['focus_char']}' 不一致。"
            )

        w_crop = w_full[:n, :n].cpu().numpy()
        cropped_list.append(w_crop)

        row_w = w_crop[focus_idx]
        top_order = np.argsort(-row_w)
        t1, t2 = int(top_order[0]), int(top_order[1])
        top1_col = f"{t1 + 1}{ex['text_norm'][t1]}"
        top2_col = f"{t2 + 1}{ex['text_norm'][t2]}"

        watch_weights = []
        for w_name, w_col in _parse_watch_cols(ex["watch_cols_raw"]):
            if 1 <= w_col <= n:
                ch_disp = ex["text_norm"][w_col - 1]
                watch_weights.append((ch_disp, w_col, float(row_w[w_col - 1])))

        pred_label = int(logits[idx].argmax().item())
        p_pos = float(probs[idx, 1].item())

        results.append({
            "id": ex["id"],
            "text": ex["text"],
            "text_norm": ex["text_norm"],
            "n_chars": n,
            "expected_label": ex["expected_label"],
            "pred_label": pred_label,
            "p_pos": p_pos,
            "focus_row": ex["focus_row"],
            "focus_char": actual_ch,
            "top1_col": top1_col,
            "top1_w": float(row_w[t1]),
            "top2_col": top2_col,
            "top2_w": float(row_w[t2]),
            "watch_weights": watch_weights,
            "diagnostics": diag,
            "out_path": Path(out_dir) / f"attn_{ex['id']}.png",
        })

    # 三图公共色标：0 到三张图全局最大值
    global_vmax = max(float(w.max()) for w in cropped_list)
    global_vmax = max(global_vmax, 1e-6)

    for w_crop, info in zip(cropped_list, results):
        _plot_single_heatmap(
            attn_np=w_crop,
            info=info,
            vmax=global_vmax,
            out_path=info["out_path"],
            is_mock=is_mock,
        )

    # §5 补充观察：转折前后调换对照句
    sup_norm = data.normalize(SUPPLEMENT_TURN_TEXT)
    sup_ids, sup_valid, _ = _encode_texts([sup_norm], stoi)
    sup_logits = model(sup_ids, sup_valid)
    sup_probs = torch.softmax(sup_logits, dim=-1)
    supplement = {
        "text": SUPPLEMENT_TURN_TEXT,
        "text_norm": sup_norm,
        "pred_label": int(sup_logits[0].argmax().item()),
        "p_pos": float(sup_probs[0, 1].item()),
    }

    payload = {
        "global_vmax": global_vmax,
        "examples": results,
        "supplement_turn": supplement,
    }
    if print_summary:
        _print_summary(payload, is_mock=is_mock)
    return payload


def _print_summary(payload: dict, is_mock: bool = False) -> None:
    tag = "（未训练自测权重）" if is_mock else ""
    print(f"\n=== Transformer 演示句预测与注意力热力图{tag} ===")
    print(f"三图公共色标范围：[0.000, {payload['global_vmax']:.4f}]")
    for r in payload["examples"]:
        exp_s = LABEL_TEXT[r["expected_label"]]
        pred_s = LABEL_TEXT[r["pred_label"]]
        print(
            f"\n[{r['id']}] {r['text_norm']}  (n={r['n_chars']}, 1/n={1.0 / r['n_chars']:.3f})\n"
            f"  预期={exp_s} | 预测={pred_s} | P(正)={r['p_pos']:.4f}\n"
            f"  关注行 {r['focus_row']}{r['focus_char']}: "
            f"Top-1={r['top1_col']}({r['top1_w']:.4f}), "
            f"Top-2={r['top2_col']}({r['top2_w']:.4f})\n"
            f"  诊断: pad_max={r['diagnostics']['max_pad_col']:.1e}, "
            f"row_sum_err={r['diagnostics']['max_row_sum_err']:.1e}\n"
            f"  图像已保存 -> {r['out_path']}"
        )
    sup = payload["supplement_turn"]
    print(
        f"\n[补充观察 · 转折改写对照] {sup['text_norm']}\n"
        f"  预测={LABEL_TEXT[sup['pred_label']]} | P(正)={sup['p_pos']:.4f}"
    )


def run_demo(
    weights_path: Path = DEFAULT_WEIGHTS,
    vocab_path: Path = DEFAULT_VOCAB,
    examples_path: Path = DEFAULT_EXAMPLES,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict:
    """供 D 的 run.py --demo 一行调用的入口。"""
    stoi = load_vocab(Path(vocab_path))
    model = load_transformer_weights(vocab_size=len(stoi), weights_path=Path(weights_path))
    return generate_heatmaps(
        model=model,
        stoi=stoi,
        examples_path=Path(examples_path),
        out_dir=Path(out_dir),
        is_mock=False,
        print_summary=True,
    )


def main():
    parser = argparse.ArgumentParser(description="任务二 · B 的注意力热力图生成脚本")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="最佳 Transformer 权重路径")
    parser.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB, help="词表 vocab.json 路径")
    parser.add_argument("--examples", type=Path, default=DEFAULT_EXAMPLES, help="演示句 examples.csv 路径")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="输出目录")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="无训练权重时用随机初始化模型自测出图流程（默认输出到 outputs/preview）",
    )
    args = parser.parse_args()

    stoi = load_vocab(args.vocab)
    if args.mock:
        torch.manual_seed(data.SEED)
        model = TransformerClassifier(vocab_size=len(stoi))
        out_dir = args.out_dir if args.out_dir != DEFAULT_OUT_DIR else DEFAULT_OUT_DIR / "preview"
        generate_heatmaps(
            model=model,
            stoi=stoi,
            examples_path=args.examples,
            out_dir=out_dir,
            is_mock=True,
            print_summary=True,
        )
    else:
        run_demo(
            weights_path=args.weights,
            vocab_path=args.vocab,
            examples_path=args.examples,
            out_dir=args.out_dir,
        )


if __name__ == "__main__":
    main()
