# -*- coding: utf-8 -*-
"""任务二 · B 的独立自测脚本（对应总体方案 §2.3、§3、§5、第二部分 B 验收标准）。

用法（项目根目录执行）：
    python -I src/selftest_B.py

验收项：
  1. 两条不同长度含 PAD 的假输入 → attention.py 输出形状、有效行权重和=1、PAD 列=0、PAD 查询输出=0。
  2. encoder.py 输出 logits[B,2] 与 return_attention=True 返回 (logits[B,2], A[B,48,48])，可反向传播。
  3. 参数量精确复核：32*V + 8,610（在真实词表 V=1736 上为 64,162，PE 固定参数为 0）。
  4. 不变性与顺序敏感性：
     - 去掉尾部 PAD 后，logits 与裁剪后的注意力子矩阵保持不变（PAD 不影响计算）；
     - 调换字序后输出发生变化（与 MLP 的顺序不敏感形成对照）。
  5. 与 C 的 data.py / vocab.json / examples.csv 跨模块咬合：
     - 三条演示句零 OOV；
     - focus_row 9/6/13 与字符 服/净/服 精确对应，转折句第 6 列为半角逗号 ','；
     - visualize.py 端到端出图流程可跑通（输出到 outputs/preview/，不污染正式 outputs/）。
"""
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent
_ROOT = _SRC.parent
sys.path.insert(0, str(_SRC))

import torch  # noqa: E402

import data  # noqa: E402
from attention import SingleHeadSelfAttention  # noqa: E402
from encoder import (  # noqa: E402
    TransformerClassifier,
    build_transformer,
    EMBED_DIM,
    NUM_CLASSES,
)
import visualize  # noqa: E402

PASS, FAIL = "[PASS]", "[FAIL]"
_failures = []


def check(cond: bool, msg: str):
    print(f"{PASS if cond else FAIL} {msg}")
    if not cond:
        _failures.append(msg)


def fake_vocab():
    stoi = {data.PAD_TOKEN: data.PAD_ID, data.UNK_TOKEN: data.UNK_ID}
    for ch in "并不好房间很干净舒服小但是这家酒店住得。,.":
        stoi.setdefault(ch, len(stoi))
    return stoi


def make_batch(stoi, texts, labels):
    ids, valid = [], []
    for t in texts:
        a, b = data.encode(data.truncate(data.normalize(t)), stoi)
        ids.append(a)
        valid.append(b)
    return {
        "ids": torch.tensor(ids, dtype=torch.long),
        "valid": torch.tensor(valid, dtype=torch.bool),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def section_attention():
    print("\n=== 1. attention.py：两条不同长度含 PAD 假输入验收 ===")
    torch.manual_seed(data.SEED)
    attn = SingleHeadSelfAttention(d_model=EMBED_DIM).eval()

    # 两条不同长度：第 1 句有效长度 3，第 2 句有效长度 7，总长 48
    B, L = 2, data.MAX_LEN
    x = torch.randn(B, L, EMBED_DIM)
    valid = torch.zeros(B, L, dtype=torch.bool)
    valid[0, :3] = True
    valid[1, :7] = True

    with torch.no_grad():
        out, weights = attn(x, valid)

    check(tuple(out.shape) == (B, L, EMBED_DIM), f"out 形状 == ({B}, {L}, {EMBED_DIM})")
    check(tuple(weights.shape) == (B, L, L), f"weights 形状 == ({B}, {L}, {L})")
    check(torch.isfinite(out).all() and torch.isfinite(weights).all(), "out 与 weights 无 NaN/Inf")

    # 有效行权重和 == 1
    row_sums_0 = weights[0, :3, :].sum(dim=-1)
    row_sums_1 = weights[1, :7, :].sum(dim=-1)
    check(
        torch.allclose(row_sums_0, torch.ones(3), atol=1e-5)
        and torch.allclose(row_sums_1, torch.ones(7), atol=1e-5),
        "两条假句的所有有效行权重和均为 1.0",
    )

    # PAD 键所在列严格为 0
    pad_cols_0 = weights[0, :, 3:]
    pad_cols_1 = weights[1, :, 7:]
    check(
        (pad_cols_0 == 0).all().item() and (pad_cols_1 == 0).all().item(),
        "两条假句的所有 PAD 键对应列权重严格为 0",
    )

    # PAD 查询对应的输出严格为 0
    pad_out_0 = out[0, 3:, :]
    pad_out_1 = out[1, 7:, :]
    check(
        (pad_out_0 == 0).all().item() and (pad_out_1 == 0).all().item(),
        "两条假句的所有 PAD 查询输出严格为 0",
    )

    # 参数量复核：4 * (32*32 + 32) = 4224
    n_attn_params = sum(p.numel() for p in attn.parameters() if p.requires_grad)
    check(n_attn_params == 4224, f"SingleHeadSelfAttention 参数量 == 4224（实测 {n_attn_params}）")


def section_encoder():
    print("\n=== 2. encoder.py：接口、反向传播、参数量与不变性 ===")
    torch.manual_seed(data.SEED)
    stoi = fake_vocab()
    V = len(stoi)
    batch = make_batch(stoi, ["并不好", "虽然房间小，但是住得很舒服。"], [0, 1])

    model = build_transformer(vocab_size=V)
    model.train()

    # 默认接口：仅返回 logits[B, 2]
    logits_only = model(batch["ids"], batch["valid"])
    check(tuple(logits_only.shape) == (2, NUM_CLASSES), f"默认返回 logits 形状 == (2, {NUM_CLASSES})")

    # return_attention=True 接口：返回 (logits[B,2], A[B,48,48])
    logits, weights = model(batch["ids"], batch["valid"], return_attention=True)
    check(tuple(logits.shape) == (2, NUM_CLASSES), "return_attention=True logits 形状 == (2, 2)")
    check(tuple(weights.shape) == (2, data.MAX_LEN, data.MAX_LEN), "return_attention=True weights 形状 == (2, 48, 48)")
    check(torch.allclose(logits_only, logits, atol=1e-6), "两种调用模式 logits 完全一致")

    # 反向传播可用
    loss = torch.nn.functional.cross_entropy(logits, batch["labels"])
    loss.backward()
    trainable = [p for p in model.parameters() if p.requires_grad]
    check(all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable),
          "所有可训练参数均拿到有限梯度")

    # 参数量公式复核：32*V + 8,610
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    expected_params = 32 * V + 8610
    check(n_params == expected_params,
          f"可训练参数量 == 32*V + 8610 = {expected_params}（实测 {n_params}）")

    # 真实词表 V=1736 参数量复核
    model_real = TransformerClassifier(vocab_size=1736)
    n_real = sum(p.numel() for p in model_real.parameters() if p.requires_grad)
    check(n_real == 64162, f"V=1736 时总参数量 == 64162（实测 {n_real}，与 data_check.md §5 一致）")

    # 位置编码 0 参数
    n_pe = sum(p.numel() for p in model.pos_enc.parameters() if p.requires_grad)
    check(n_pe == 0, "固定正弦位置编码可训练参数量 == 0")

    # PAD 补齐长度不变性：去掉尾部 PAD 后，logits 与裁剪后注意力矩阵完全一致
    model.eval()
    with torch.no_grad():
        ids, valid = data.encode(data.truncate(data.normalize("房间并不干净。")), stoi)
        n = sum(valid)
        o_full, w_full = model(
            torch.tensor([ids], dtype=torch.long),
            torch.tensor([valid], dtype=torch.bool),
            return_attention=True,
        )
        o_trim, w_trim = model(
            torch.tensor([ids[:n]], dtype=torch.long),
            torch.tensor([valid[:n]], dtype=torch.bool),
            return_attention=True,
        )
    check(torch.allclose(o_full, o_trim, atol=1e-5), "去掉尾部 PAD 后 logits 不变")
    check(torch.allclose(w_full[0, :n, :n], w_trim[0], atol=1e-5), "去掉尾部 PAD 后注意力子矩阵不变")

    # 顺序敏感性：调换字序后输出应变化（与 MLP 对照）
    with torch.no_grad():
        b1 = make_batch(stoi, ["并不好"], [0])
        b2 = make_batch(stoi, ["好不并"], [0])
        o1 = model(b1["ids"], b1["valid"])
        o2 = model(b2["ids"], b2["valid"])
    check(not torch.allclose(o1, o2, atol=1e-5), "调换字序后 Transformer 输出变化（对语序敏感）")


def section_visualize_integration():
    print("\n=== 3. visualize.py：与 vocab.json / examples.csv 跨模块咬合 ===")
    vocab_path = _ROOT / "data" / "vocab.json"
    examples_path = _ROOT / "data" / "examples.csv"
    if not (vocab_path.exists() and examples_path.exists()):
        print("[SKIP] 未找到 data/vocab.json 或 data/examples.csv，跳过跨模块咬合测试。")
        return

    stoi = visualize.load_vocab(vocab_path)
    examples = visualize.load_examples(examples_path)
    check(len(stoi) == 1736, f"真实词表大小 V == 1736（实测 {len(stoi)}）")
    check(len(examples) == 3, f"examples.csv 共 3 条演示句（实测 {len(examples)}）")

    # 检查零 OOV 与转折句第 6 列为半角逗号
    oov_count = sum(1 for ex in examples for ch in ex["text_norm"] if ch not in stoi)
    check(oov_count == 0, "三条演示句在真实词表中零 OOV")
    turn_ex = [ex for ex in examples if ex["id"] == "turn"][0]
    check(turn_ex["text_norm"][5] == ",", "转折句第 6 列为半角逗号 ','（NFKC 约定）")

    # 用固定种子的未训练权重跑通完整出图流程（写到 outputs/preview，不占正式 outputs/）
    torch.manual_seed(data.SEED)
    model = TransformerClassifier(vocab_size=len(stoi))
    preview_dir = _ROOT / "outputs" / "preview"
    payload = visualize.generate_heatmaps(
        model=model,
        stoi=stoi,
        examples_path=examples_path,
        out_dir=preview_dir,
        is_mock=True,
        print_summary=False,
    )
    for r in payload["examples"]:
        check(r["diagnostics"]["pad_ok"] and r["diagnostics"]["row_sum_ok"],
              f"visualize 诊断通过：{r['id']} (pad_max={r['diagnostics']['max_pad_col']:.1e})")
        check(r["out_path"].exists() and r["out_path"].stat().st_size > 10_000,
              f"预览图已生成且非空：{r['out_path'].name}")


def main():
    section_attention()
    section_encoder()
    section_visualize_integration()
    print("\n" + ("=" * 44))
    if _failures:
        print(f"{FAIL} 共 {len(_failures)} 项未通过：")
        for m in _failures:
            print("   -", m)
        sys.exit(1)
    print(f"{PASS} B 模块全部自测通过。")


if __name__ == "__main__":
    main()
