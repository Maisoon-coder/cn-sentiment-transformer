# -*- coding: utf-8 -*-
"""src/train_eval.py —— D（训练、集成、代码主讲）的模块。

职责：把 C 的数据 + B/C 的模型，训成"能拿上台的数字"。
本文件只做**调度与记录**，不写模型结构（B/C 的文件）、不写数据清洗（C 的文件）。

方案约定的四条规则（团队方案 §4）：
  1. 轮数上限 5，按**验证集 macro-F1** 选最佳权重（测试集只在最后评一次）；
  2. 连续 patience=2 轮没有严格提升就早停，并列时保留**较早**那一轮；
  3. 三个模型必须看到**完全相同的样本顺序**：每个模型开始前都 set_seed(42) 并重建 DataLoader；
  4. 计时到秒，用来对照两条验收线：三模型首轮合计 ≤100 秒、全流程 ≤600 秒。

产物（都在 outputs/）：
  metrics.csv            每个模型一行：准确率、macro-F1、答对条数、参数量、耗时、最佳轮
  train_log_{model}.csv  每轮的训练损失/验证指标/耗时（排查用）
  best_{model}.pt        最佳权重 + 当时的配置与指标
  preds_{model}.csv      测试集逐条预测：原文、真实标签、预测、正类概率（E 做错例分析用）

跑法：
    .venv\\Scripts\\python.exe -m src.train_eval --models mlp textcnn
    .venv\\Scripts\\python.exe run.py
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
# C 的代码用 `import data` 的写法，所以要把 src/ 和项目根都放进搜索路径
for p in (str(SRC), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import data as data_mod  # noqa: E402  C 的模块（原样使用，不改）
from baselines import build_baseline  # noqa: E402  C 的两个基线
from config import CFG, MODEL_NAMES  # noqa: E402
from utils import (  # noqa: E402
    Timer,
    compute_metrics,
    count_parameters,
    save_checkpoint,
    save_json,
    set_seed,
)

DEVICE = CFG.train.device
METRICS_CSV = "metrics.csv"


# --------------------------------------------------------------------------- #
# 一、口径校验：C 的常量必须与 config.py 一致（不一致就是"结果不可复现"）
# --------------------------------------------------------------------------- #
def check_contract(records, stoi) -> Dict[str, object]:
    """在训练前把数据契约逐条核对一遍，任何一条不符就立刻报错。

    为什么要有这一步：C 的 data.py 自己写了 MAX_LEN/SEED 等常量，没有 import config.py。
    万一有人只改了一边，训练照样能跑完，但结果和 PPT 上的数字对不上，而且很难查。
    """
    checks = [
        ("max_len", CFG.data.max_len, data_mod.MAX_LEN),
        ("seed", CFG.train.seed, data_mod.SEED),
        ("pad_id", CFG.data.pad_id, data_mod.PAD_ID),
        ("unk_id", CFG.data.unk_id, data_mod.UNK_ID),
        ("n_train", CFG.data.n_train, sum(1 for r in records if r["split"] == "train")),
        ("n_val", CFG.data.n_val, sum(1 for r in records if r["split"] == "val")),
        ("n_test", CFG.data.n_test, sum(1 for r in records if r["split"] == "test")),
    ]
    bad = [(n, a, b) for n, a, b in checks if a != b]
    if bad:
        detail = "\n".join(f"  {n}: config.py={a}  data.py/实际={b}" for n, a, b in bad)
        raise AssertionError(
            "数据契约不一致，先对齐再训练（改 config.py 或找 C 改 data.py）：\n" + detail
        )

    # 三个集合不得有重复样本（C 已保证，这里再验一次，成本极低）
    buckets: Dict[str, set] = {"train": set(), "val": set(), "test": set()}
    for r in records:
        buckets[r["split"]].add(r["hash"])
    overlap = {
        "train&val": len(buckets["train"] & buckets["val"]),
        "train&test": len(buckets["train"] & buckets["test"]),
        "val&test": len(buckets["val"] & buckets["test"]),
    }
    if any(overlap.values()):
        raise AssertionError(f"划分之间存在重复样本：{overlap}")

    return {
        "checks": checks,
        "overlap": overlap,
        "vocab_size": len(stoi),
        "records": len(records),
    }


# --------------------------------------------------------------------------- #
# 二、模型工厂：给 B 的 Transformer 留一个插槽
# --------------------------------------------------------------------------- #
def get_model(name: str, vocab_size: int) -> nn.Module:
    """按名字造模型。mlp / textcnn 来自 C；transformer 等 B 的 encoder.py 到位后接上。"""
    name = name.lower()
    if name in ("mlp", "cnn", "textcnn"):
        return build_baseline(name, vocab_size)

    if name == "transformer":
        try:
            from encoder import TransformerClassifier  # B 的模块
        except ModuleNotFoundError as e:
            raise NotImplementedError(
                "transformer 还没接入：等 B 交付 src/encoder.py 后，把这里改成\n"
                "    from encoder import TransformerClassifier\n"
                "    return TransformerClassifier(vocab_size)\n"
                f"（当前导入失败：{e.name}）"
            ) from e
        return TransformerClassifier(vocab_size)

    raise ValueError(f"未知模型：{name}（可选 {MODEL_NAMES}）")


def transformer_ready() -> bool:
    """B 的模块是否就位（不抛异常，只回答是/否）。"""
    try:
        get_model("transformer", CFG.model.vocab_size)
        return True
    except (NotImplementedError, ModuleNotFoundError):
        return False
    except Exception:
        return True  # 能构造但其它小问题，交给真正训练时暴露


def shared_embedding_init(vocab_size: int) -> torch.Tensor:
    """三个模型共用同一份初始字向量（方案 §4），保证对比公平。

    固定生成器，保证每次运行都得到同一份；第 0 行（PAD）强制置零，
    与 nn.Embedding(padding_idx=0) 的约定保持一致。
    """
    g = torch.Generator().manual_seed(CFG.train.seed)
    emb = torch.randn(vocab_size, CFG.model.embed_dim, generator=g)
    emb[CFG.data.pad_id].zero_()
    return emb


def apply_shared_embedding(model: nn.Module, emb_init: torch.Tensor) -> bool:
    """把共享初值写进模型的 embedding 层；找不到就叫 embedding 自己初始化。"""
    emb = getattr(model, "embed", None)
    if not isinstance(emb, nn.Embedding):
        return False
    with torch.no_grad():
        emb.weight.copy_(emb_init)
    return True


# --------------------------------------------------------------------------- #
# 三、训练 / 评估 / 逐条预测
# --------------------------------------------------------------------------- #
def train_one_epoch(model, loader, optimizer, criterion):
    """训练一轮，返回平均损失与耗时（秒）。"""
    model.train()
    total_loss, total_n = 0.0, 0
    with Timer("epoch") as t:
        for batch in loader:
            ids, valid = batch["ids"].to(DEVICE), batch["valid"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)
            optimizer.zero_grad()
            logits = model(ids, valid)
            loss = criterion(logits, labels)
            loss.backward()
            if CFG.train.grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), CFG.train.grad_clip)
            optimizer.step()
            total_loss += float(loss.item()) * labels.size(0)
            total_n += labels.size(0)
    return total_loss / max(total_n, 1), t.elapsed


@torch.no_grad()
def evaluate(model, loader, criterion=None) -> Dict[str, object]:
    """在验证/测试集上评一遍，返回 acc / macro-F1 / 混淆矩阵（可选损失）。"""
    model.eval()
    ys: List[int] = []
    ps: List[int] = []
    total_loss, total_n = 0.0, 0
    for batch in loader:
        ids, valid = batch["ids"].to(DEVICE), batch["valid"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)
        logits = model(ids, valid)
        if criterion is not None:
            total_loss += float(criterion(logits, labels).item()) * labels.size(0)
        total_n += labels.size(0)
        ys.extend(labels.tolist())
        ps.extend(logits.argmax(-1).tolist())
    m = compute_metrics(ys, ps, num_classes=CFG.data.num_classes)
    m["loss"] = total_loss / max(total_n, 1) if criterion is not None else None
    return m


@torch.no_grad()
def predict_rows(model, records, stoi, split="test") -> List[Dict[str, object]]:
    """按数据集原始顺序逐条预测，带上原文，供 E 做错例分析。

    不经过 DataLoader 取文本，而是直接用 SentimentDataset 的 rows，
    这样"第 i 条预测"和"第 i 条原文"一定对得上（DataLoader 里只有 id，没有文本）。
    """
    model.eval()
    ds = data_mod.SentimentDataset(records, stoi, split)
    rows: List[Dict[str, object]] = []
    for i in range(len(ds)):
        ids, valid, label = ds[i]
        logits = model(ids.unsqueeze(0), valid.unsqueeze(0))
        prob = torch.softmax(logits, dim=-1)[0, 1].item()
        pred = int(logits.argmax(-1).item())
        rows.append(
            {
                "text": ds.rows[i]["text"],
                "label": int(label.item()),
                "pred": pred,
                "p_positive": round(prob, 4),
                "correct": int(pred == int(label.item())),
            }
        )
    return rows


def write_rows(rows: List[Dict[str, object]], path: Path, fields: Optional[List[str]] = None) -> None:
    """写 CSV（utf-8-sig，Excel/WPS 打开中文不乱码）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0].keys())
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- #
# 四、单个模型的完整流程：训练 → 选模 → 早停 → 测试 → 落盘
# --------------------------------------------------------------------------- #
def run_model(name: str, records, stoi, emb_init, epochs: int) -> Dict[str, object]:
    print(f"\n{'-' * 66}\n[{name}] 开始训练\n{'-' * 66}")

    # ① 每个模型都重置种子 + 重建 DataLoader：三个模型拿到同一份"考卷顺序"
    set_seed(CFG.train.seed)
    loaders = data_mod.make_loaders(records, stoi, batch_size=CFG.data.batch_size, seed=CFG.train.seed)

    # ② 建模型，并把共享初值写进 embedding
    model = get_model(name, len(stoi)).to(DEVICE)
    used_shared = apply_shared_embedding(model, emb_init)
    n_param = count_parameters(model)
    print(f"  参数量 {n_param:,} | embedding 用共享初值: {'是' if used_shared else '否（该模型无 .embed）'}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=CFG.train.lr)

    # ③ 训练 + 按验证 macro-F1 选模 + 早停
    best_f1, best_epoch, best_state = -1.0, 0, None
    bad, epoch_rows = 0, []
    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        train_loss, epoch_sec = train_one_epoch(model, loaders["train"], optimizer, criterion)
        val = evaluate(model, loaders["val"], criterion)
        improved = val["f1_macro"] > best_f1
        if improved:
            best_f1, best_epoch = val["f1_macro"], epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        epoch_rows.append(
            {
                "model": name,
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_acc": round(val["acc"], 4),
                "val_f1": round(val["f1_macro"], 4),
                "epoch_sec": round(epoch_sec, 2),
            }
        )
        print(
            f"  ep{epoch}  train_loss={train_loss:.4f}  "
            f"val_acc={val['acc']:.4f}  val_f1={val['f1_macro']:.4f}  "
            f"{epoch_sec:.2f}s  {'<-best' if improved else ''}"
        )
        if bad >= CFG.train.patience:
            print(f"  连续 {bad} 轮无提升，早停（最佳第 {best_epoch} 轮）")
            break
    train_sec = time.perf_counter() - t_start

    # ④ 载入最佳权重，测试集只评这一次
    assert best_state is not None
    model.load_state_dict(best_state)
    val_best = evaluate(model, loaders["val"], criterion)
    test = evaluate(model, loaders["test"], criterion)
    correct = int(round(test["acc"] * test["n"]))
    print(
        f"  测试: {correct}/{test['n']} acc={test['acc']:.4f} f1={test['f1_macro']:.4f} | "
        f"总耗时 {train_sec:.1f}s"
    )

    # ⑤ 落盘：本轮日志、最佳权重、逐条预测
    out = CFG.out_dir
    write_rows(epoch_rows, out / f"train_log_{name}.csv")
    ckpt = out / f"best_{name}.pt"
    save_checkpoint(
        model,
        ckpt,
        extra={
            "model_name": name,
            "epoch": best_epoch,
            "val_acc": val_best["acc"],
            "val_f1": val_best["f1_macro"],
            "vocab_size": len(stoi),
            "n_params": n_param,
        },
    )
    preds = predict_rows(model, records, stoi, split="test")
    write_rows(preds, out / f"preds_{name}.csv")

    # 相对路径只用于日志好看；若输出目录不在项目内（例如测试用临时目录，
    # 或用户传了绝对路径），relative_to 会抛 ValueError，这里退回绝对路径。
    try:
        ckpt_display = str(ckpt.relative_to(ROOT))
    except ValueError:
        ckpt_display = str(ckpt)

    return {
        "model": name,
        "seed": CFG.train.seed,
        "vocab_size": len(stoi),
        "n_params": n_param,
        "epochs_cap": epochs,
        "epochs_run": len(epoch_rows),
        "best_epoch": best_epoch,
        "val_acc": round(val_best["acc"], 4),
        "val_f1": round(val_best["f1_macro"], 4),
        "test_correct": correct,
        "n_test": test["n"],
        "test_acc": round(test["acc"], 4),
        "test_f1": round(test["f1_macro"], 4),
        "train_sec": round(train_sec, 2),
        "avg_epoch_sec": round(train_sec / len(epoch_rows), 2),
        "first_epoch_sec": epoch_rows[0]["epoch_sec"],
        "ckpt": ckpt_display,
    }


# --------------------------------------------------------------------------- #
# 五、入口：跑完指定模型，写 metrics.csv，打印验收判断
# --------------------------------------------------------------------------- #
def main(models: Optional[List[str]] = None, epochs: Optional[int] = None) -> int:
    models = [m.lower() for m in (models or list(MODEL_NAMES))]
    epochs = int(epochs or CFG.train.epochs)
    CFG.ensure_dirs()

    t_all = time.perf_counter()
    t_load = time.perf_counter()
    records, stoi, stats = data_mod.prepare(write=False)
    contract = check_contract(records, stoi)
    print(f"数据就绪：{contract['records']} 条，V={contract['vocab_size']}，"
          f"三集合无重叠，加载 {time.perf_counter() - t_load:.2f}s")

    emb_init = shared_embedding_init(len(stoi))
    rows, skipped = [], []
    for name in models:
        if name == "transformer" and not transformer_ready():
            skipped.append(name)
            print(f"\n[跳过] {name}：B 的 src/encoder.py 尚未交付（接口已就位，见 get_model）")
            continue
        rows.append(run_model(name, records, stoi, emb_init, epochs))

    if not rows:
        print("\n没有任何模型跑成，检查 --models 或 B/C 的交付。")
        return 1

    write_rows(rows, CFG.out_dir / METRICS_CSV)
    save_json({"contract": contract, "env": {"torch": torch.__version__}, "stats": stats},
              CFG.out_dir / "data_check.json")

    # ---- 汇总表 ----
    print("\n" + "=" * 78)
    print(f"{'模型':<12}{'参数量':>9}{'轮':>4}{'最佳轮':>6}{'测试答对':>10}"
          f"{'测试acc':>9}{'测试F1':>8}{'总耗时s':>9}")
    print("-" * 78)
    for r in rows:
        print(f"{r['model']:<12}{r['n_params']:>9,}{r['epochs_run']:>4}{r['best_epoch']:>6}"
              f"{str(r['test_correct']) + '/' + str(r['n_test']):>10}"
              f"{r['test_acc']:>9.4f}{r['test_f1']:>8.4f}{r['train_sec']:>9.1f}")
    print("=" * 78)

    # ---- 验收线 ----
    first_round = sum(r["first_epoch_sec"] for r in rows)
    total = time.perf_counter() - t_all
    print(f"首轮三模型训练合计 {first_round:.1f}s / 验收线 {CFG.train.first_round_budget_sec}s "
          f"-> {'达标' if first_round <= CFG.train.first_round_budget_sec else '超时，按方案 §8 降级'}")
    print(f"本次全流程 {total:.1f}s / 验收线 {CFG.train.time_budget_sec}s "
          f"-> {'达标' if total <= CFG.train.time_budget_sec else '超时'}")
    if skipped:
        print(f"未跑模型：{', '.join(skipped)}（等 B 交付）")
    print(f"\n成绩单: {CFG.out_dir / METRICS_CSV}")
    print(f"权重:   {CFG.out_dir}/best_*.pt   逐条预测: {CFG.out_dir}/preds_*.csv")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="训练并评估三个模型，产出 metrics.csv")
    p.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=list(MODEL_NAMES))
    p.add_argument("--epochs", type=int, default=CFG.train.epochs)
    a = p.parse_args()
    sys.exit(main(a.models, a.epochs))
