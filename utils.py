# -*- coding: utf-8 -*-
"""utils.py —— 全组共用的"底座"：固定种子、计时、评估、参数量、日志。

为什么单独一个文件：
- 固定随机种子是任务书的硬性要求，必须只有一处实现（否则两个人写法不同，结果对不上）；
- 准确率/F1 的计算必须只有一处实现（否则 PPT 上的数字和代码跑出来的对不上）。

对应 S1 产物 P2。任何人都不要再自己写一遍 set_seed / accuracy。
"""

from __future__ import annotations

import json
import logging
import os
import random
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from config import CFG


# --------------------------------------------------------------------------- #
# 一、可复现：固定随机种子
# --------------------------------------------------------------------------- #
def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """一次性固定 python / numpy / torch 三个随机源。

    只固定 torch.manual_seed 是不够的：DataLoader 的 shuffle、numpy 的采样、
    python 的 random 都会引入随机性，最后表现为"两次跑结果差一点"。
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 无 GPU 也无害

    if deterministic:
        # 让 cuBLAS/卷积等算子走确定性实现；CPU 上影响很小，但能保证逐位一致
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:  # 老版本签名不同，忽略即可
            pass
        try:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        except Exception:
            pass

    if CFG.train.num_threads > 0:
        torch.set_num_threads(CFG.train.num_threads)


def seed_worker(worker_id: int) -> None:
    """给 DataLoader 的 worker 单独设种子（num_workers>0 时才需要）。"""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# --------------------------------------------------------------------------- #
# 二、计时：答辩时要能说出"单模型几分几秒"
# --------------------------------------------------------------------------- #
class Timer:
    """with Timer() as t: ... 之后用 t.elapsed 取秒数。"""

    def __init__(self, name: str = ""):
        self.name = name
        self.elapsed: float = 0.0

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.elapsed = time.perf_counter() - self._t0

    def __str__(self) -> str:
        return f"{self.name} {self.elapsed:.1f}s" if self.name else f"{self.elapsed:.1f}s"


# --------------------------------------------------------------------------- #
# 三、评估指标：不依赖 sklearn，避免装包问题，也便于逐行讲清楚
# --------------------------------------------------------------------------- #
def compute_metrics(
    y_true: Sequence[int], y_pred: Sequence[int], num_classes: int = 2
) -> Dict[str, Any]:
    """返回 accuracy / macro-F1 / 每类精确率召回率 / 混淆矩阵。

    混淆矩阵约定：行 = 真实类别，列 = 预测类别，cm[i][j] = 真实 i 被判成 j 的条数。
    组员5 做"哪类最容易错"的分析时，直接看对角线之外的值。
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    n = len(y_true)
    if n == 0:
        raise ValueError("y_true 为空，检查 DataLoader 是否读到了数据")

    acc = float((y_true == y_pred).mean())

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    per_class: List[Dict[str, float]] = []
    for c in range(num_classes):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class.append(
            {"class": c, "precision": precision, "recall": recall, "f1": f1, "support": int(cm[c, :].sum())}
        )

    macro_f1 = float(np.mean([m["f1"] for m in per_class]))
    return {
        "acc": acc,
        "f1_macro": macro_f1,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "n": n,
    }


def format_metrics(m: Dict[str, Any], names: Sequence[str] = ("负面", "正面")) -> str:
    """把指标拍成一行，方便写进日志和 results/metrics.csv。"""
    parts = [f"acc={m['acc']:.4f}", f"f1={m['f1_macro']:.4f}"]
    for pc in m["per_class"]:
        c = pc["class"]
        name = names[c] if c < len(names) else str(c)
        parts.append(f"{name}[P={pc['precision']:.3f} R={pc['recall']:.3f}]")
    return " ".join(parts)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: Iterable,
    criterion: Optional[nn.Module] = None,
    device: str = "cpu",
    return_predictions: bool = False,
) -> Dict[str, Any]:
    """在给定 DataLoader 上跑一遍评估，返回 loss + 指标（可选返回逐条预测）。"""
    model.eval()
    device = torch.device(device)
    total_loss = 0.0
    total_n = 0
    all_true: List[int] = []
    all_pred: List[int] = []

    for batch in loader:
        # 兼容两种批次形态：
        #   dict  -> 团队方案 §2.3 的 {ids, valid, labels}，三个模型都走这条；
        #   tuple -> (ids, labels)，留给以后可能出现的简化写法。
        if isinstance(batch, dict):
            input_ids = batch["ids"].to(device)
            valid = batch["valid"].to(device)
            labels = batch["labels"].to(device)
            logits = model(input_ids, valid)
        else:
            input_ids, labels = batch[0].to(device), batch[1].to(device)
            logits = model(input_ids)
        if criterion is not None:
            loss = criterion(logits, labels)
            total_loss += float(loss.item()) * labels.size(0)
        total_n += labels.size(0)
        all_true.extend(labels.cpu().tolist())
        all_pred.extend(logits.argmax(dim=-1).cpu().tolist())

    metrics = compute_metrics(all_true, all_pred, num_classes=CFG.data.num_classes)
    metrics["loss"] = total_loss / max(total_n, 1) if criterion is not None else None
    if return_predictions:
        metrics["y_true"] = all_true
        metrics["y_pred"] = all_pred
    return metrics


# --------------------------------------------------------------------------- #
# 四、参数量：PPT 上"<1M"这句话必须由这里打印
# --------------------------------------------------------------------------- #
def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    params = model.parameters()
    return sum(p.numel() for p in params if (p.requires_grad or not trainable_only))


def describe_model(model: nn.Module, name: str = "") -> str:
    n = count_parameters(model)
    n_all = count_parameters(model, trainable_only=False)
    head = f"{name} " if name else ""
    return f"{head}可训练参数 = {n:,}（全部 {n_all:,}）"


# --------------------------------------------------------------------------- #
# 五、日志与 JSON：让"结果可追溯"
# --------------------------------------------------------------------------- #
def setup_logger(name: str = "run", log_file: Optional[Path] = None) -> logging.Logger:
    """同时输出到控制台和文件。默认写到 outputs/run_YYYYmmdd_HHMMSS.log。"""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S")

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    if log_file is None:
        CFG.ensure_dirs()
        log_file = CFG.out_dir / f"{name}_{now_str()}.log"
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def now_str() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_json(obj: Any, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
# 六、模型存取。checkpoints 里同时存 cfg，保证"旧模型知道自己是按什么参数训的"
#
# 键名约定：用 "model_state_dict"（PyTorch 生态的通用写法）。
# 原因：B 的 visualize.py 加载权重时按 model_state_dict / state_dict / model 三个键名
# 依次尝试，用 "model_state" 会匹配不上、直接抛 unexpected key。这个坑只有真跑一遍才会暴露。
# --------------------------------------------------------------------------- #
STATE_KEYS = ("model_state_dict", "state_dict", "model_state")


def save_checkpoint(model: nn.Module, path: Path, extra: Optional[dict] = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {"model_state_dict": model.state_dict(), "config": CFG.to_dict()}
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(model: nn.Module, path: Path, strict: bool = True) -> dict:
    """加载权重，兼容三种历史键名（model_state_dict / state_dict / model_state）。"""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    for key in STATE_KEYS:
        if isinstance(payload, dict) and key in payload:
            model.load_state_dict(payload[key], strict=strict)
            break
    else:
        # 传入的就是裸 state_dict
        model.load_state_dict(payload, strict=strict)
    return payload


if __name__ == "__main__":
    # 自检：这些断言在 S1 验收时应该全部通过
    set_seed(42)
    a = torch.randn(3)
    set_seed(42)
    b = torch.randn(3)
    assert torch.allclose(a, b), "固定种子失效"

    m = compute_metrics([0, 0, 1, 1], [0, 1, 1, 1])
    assert m["acc"] == 0.75, m
    assert m["confusion_matrix"] == [[1, 1], [0, 2]], m

    with Timer("sleep") as t:
        time.sleep(0.05)
    assert t.elapsed >= 0.05

    CFG.ensure_dirs()
    print("utils 自检通过")
    print("  set_seed 可复现: OK")
    print("  compute_metrics:", format_metrics(m))
    print("  Timer:", t)
    print("  输出目录:", CFG.out_dir, "| 数据目录:", CFG.data.path(""))
