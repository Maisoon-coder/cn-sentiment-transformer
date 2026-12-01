# -*- coding: utf-8 -*-
"""任务二 · C 的数据工程模块。

职责（对应总体方案 §1、§2）：
  1. 清洗 ChnSentiCorp_htl_all.csv：NFKC 规范化、去空白、删空文本与非法标签、
     合并同文同标签、剔除同文异标签、按截断后的可见序列再查重。
  2. 用种子 42 在每类内打乱，取正负各 600 条，按 480/60/60 分层划分。
  3. 仅用训练集可见字符建字符级词表（PAD=0, UNK=1, V≤2000）。
  4. 把每句编码成 ids[48] / valid[48]，并提供 DataLoader。

设计说明：清洗、划分、建词表只用 Python 标准库，可脱离 torch 直接生成
splits.csv / vocab.json；张量与 DataLoader 部分在用到时才导入 torch。

接口约定（§2.3）：每批返回
    ids:    long[B, 48]      字符 id，右侧补 PAD
    valid:  bool[B, 48]      True=真实字符，False=PAD
    labels: long[B]          0=负，1=正
"""
import csv
import hashlib
import json
import random
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

# ---- 固定配置（§1、§4、§6）-------------------------------------------------
SEED = 42
MAX_LEN = 48           # 最长字符数
HEAD_KEEP = 24         # 超长时保留的前 24 字
TAIL_KEEP = 24         # 超长时保留的后 24 字
PER_CLASS = 600        # 每类抽样条数
SPLIT_SIZES = {"train": 480, "val": 60, "test": 60}  # 每类的划分（正负各一份）
MAX_VOCAB = 2000       # 含 PAD、UNK 的词表上限
PAD_ID, UNK_ID = 0, 1
PAD_TOKEN, UNK_TOKEN = "<pad>", "<unk>"

# 允许增大默认字段上限，防止长评论触发 csv 的字段大小限制
csv.field_size_limit(10 ** 7)

_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = _ROOT / "data" / "ChnSentiCorp_htl_all.csv"
SPLITS_CSV = _ROOT / "data" / "splits.csv"
VOCAB_JSON = _ROOT / "data" / "vocab.json"


# ---- 文本规范化与截断 ------------------------------------------------------
def normalize(text):
    """NFKC 规范化并去掉所有空白字符；保留标点、否定词、程度词、转折词。"""
    text = unicodedata.normalize("NFKC", text)
    return "".join(ch for ch in text if not ch.isspace())


def truncate(chars):
    """超过 48 字时保留前 24 与后 24，兼顾评论开头和结尾。"""
    if len(chars) <= MAX_LEN:
        return chars
    return chars[:HEAD_KEEP] + chars[-TAIL_KEEP:]


def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---- 清洗 ------------------------------------------------------------------
def load_and_clean(raw_csv=RAW_CSV):
    """读取原始 CSV，返回清洗后的 [(label, text), ...] 以及一份统计字典。

    清洗顺序（§1 首选数据的切法）：
      ① 规范化、去空白；② 删空文本、非法标签；
      ③ 按“截断后可见序列”合并同文同标签、剔除同文异标签。
    返回的每条文本已是截断后的最终可见序列，保证与入模输入一致。
    """
    raw_rows = 0
    dropped_bad_label = 0
    dropped_empty = 0
    # key = 截断后文本；value = 标签集合、出现计数、是否曾由超长截断得到
    by_text = defaultdict(lambda: {"labels": set(), "count": 0, "truncated": False})

    with open(raw_csv, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_rows += 1
            label_raw = (row.get("label") or "").strip()
            if label_raw not in ("0", "1"):
                dropped_bad_label += 1
                continue
            full = normalize(row.get("review") or "")
            text = truncate(full)
            if not text:                      # 空句在入模前剔除
                dropped_empty += 1
                continue
            entry = by_text[text]
            entry["labels"].add(int(label_raw))
            entry["count"] += 1
            if len(full) > MAX_LEN:           # 该条确实发生过截断
                entry["truncated"] = True

    cleaned = []            # [(label, text), ...]
    trunc_flag = {}         # text -> 是否由截断得到，供分集合统计
    dropped_conflict = 0
    merged_dups = 0
    for text, entry in by_text.items():
        if len(entry["labels"]) != 1:         # 同文异标签：整组剔除
            dropped_conflict += 1
            continue
        merged_dups += entry["count"] - 1     # 同文同标签：合并，记录被合并数
        label = next(iter(entry["labels"]))
        cleaned.append((label, text))
        trunc_flag[text] = entry["truncated"]

    stats = {
        "raw_rows": raw_rows,
        "dropped_bad_label": dropped_bad_label,
        "dropped_empty": dropped_empty,
        "dropped_conflict_groups": dropped_conflict,
        "merged_duplicate_rows": merged_dups,
        "unique_after_clean": len(cleaned),
        "pos_after_clean": sum(1 for lab, _ in cleaned if lab == 1),
        "neg_after_clean": sum(1 for lab, _ in cleaned if lab == 0),
    }
    return cleaned, trunc_flag, stats


# ---- 分层抽样与划分 --------------------------------------------------------
def make_splits(cleaned):
    """按种子 42 在每类内打乱，取正负各 600，分别按 480/60/60 切分。

    返回 records: [{"hash","text","label","split"}, ...]，按 split、label 稳定排序。
    """
    pos = sorted(text for lab, text in cleaned if lab == 1)   # 稳定顺序
    neg = sorted(text for lab, text in cleaned if lab == 0)
    if len(pos) < PER_CLASS or len(neg) < PER_CLASS:
        raise ValueError(
            f"清洗后样本不足：正 {len(pos)}、负 {len(neg)}，各需 {PER_CLASS} 条。"
        )

    rng = random.Random(SEED)
    rng.shuffle(pos)
    rng.shuffle(neg)
    pos, neg = pos[:PER_CLASS], neg[:PER_CLASS]

    records = []
    for label, pool in ((1, pos), (0, neg)):
        i = 0
        for split, n in SPLIT_SIZES.items():
            for text in pool[i:i + n]:
                records.append({
                    "hash": sha256(text), "text": text,
                    "label": label, "split": split,
                })
            i += n
    order = {"train": 0, "val": 1, "test": 2}
    records.sort(key=lambda r: (order[r["split"]], -r["label"], r["hash"]))
    return records


# ---- 词表（仅训练集）-------------------------------------------------------
def build_vocab(records):
    """只用训练集可见字符计频：频次降序、同频按字符 Unicode 排序；V≤2000。"""
    counter = Counter()
    for r in records:
        if r["split"] == "train":
            counter.update(r["text"])
    # 先按字符排序保证同频稳定，再按 (-频次) 稳定排序
    ordered = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
    stoi = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
    for ch, _ in ordered:
        if len(stoi) >= MAX_VOCAB:            # 预留 PAD、UNK 后封顶
            break
        stoi[ch] = len(stoi)
    return stoi


def encode(text, stoi):
    """把一句文本编码成定长 ids 与 valid（右侧补 PAD）。"""
    ids = [stoi.get(ch, UNK_ID) for ch in text[:MAX_LEN]]
    valid = [True] * len(ids)
    pad = MAX_LEN - len(ids)
    ids += [PAD_ID] * pad
    valid += [False] * pad
    return ids, valid


# ---- 产物落盘 --------------------------------------------------------------
def write_splits(records, path=SPLITS_CSV):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["hash", "label", "split", "text"])
        writer.writeheader()
        for r in records:
            writer.writerow({k: r[k] for k in ("hash", "label", "split", "text")})


def write_vocab(stoi, path=VOCAB_JSON):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(stoi, f, ensure_ascii=False, indent=2)


def truncation_ratios(records, trunc_flag):
    """按集合精确统计截断比例：被选入该集合且原文超长的样本占比。"""
    out = {}
    for split in SPLIT_SIZES:
        rows = [r for r in records if r["split"] == split]
        n_trunc = sum(1 for r in rows if trunc_flag.get(r["text"], False))
        out[split] = {
            "truncated": n_trunc,
            "total": len(rows),
            "ratio": round(n_trunc / len(rows), 4) if rows else 0.0,
        }
    return out


def prepare(raw_csv=RAW_CSV, write=True):
    """一键完成清洗→划分→建词表，可选落盘。返回 (records, stoi, stats)。"""
    cleaned, trunc_flag, stats = load_and_clean(raw_csv)
    records = make_splits(cleaned)
    stoi = build_vocab(records)
    stats["vocab_size"] = len(stoi)
    stats["seed"] = SEED
    # 交集校验：三集合 hash 不相交
    buckets = defaultdict(set)
    for r in records:
        buckets[r["split"]].add(r["hash"])
    stats["hash_overlap"] = {
        "train&val": len(buckets["train"] & buckets["val"]),
        "train&test": len(buckets["train"] & buckets["test"]),
        "val&test": len(buckets["val"] & buckets["test"]),
    }
    stats["truncation"] = truncation_ratios(records, trunc_flag)
    if write:
        write_splits(records)
        write_vocab(stoi)
    return records, stoi, stats


# ---- 张量与 DataLoader（用到时才依赖 torch）--------------------------------
def _require_torch():
    try:
        import torch  # noqa: F401
    except ImportError as e:  # 给出可执行的提示而非裸异常
        raise ImportError(
            "张量/DataLoader 功能需要 PyTorch：pip install torch。"
            "清洗、划分、建词表不需要 torch。"
        ) from e
    return torch


class SentimentDataset:
    """把 records 中某个 split 编码成张量样本。

    返回单样本 (ids:long[48], valid:bool[48], label:long[])。
    批内拼接由 collate 完成，产出 §2.3 约定的 ids/valid/labels。
    """

    def __init__(self, records, stoi, split):
        self.torch = _require_torch()
        self.rows = [r for r in records if r["split"] == split]
        self.stoi = stoi

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        torch = self.torch
        r = self.rows[i]
        ids, valid = encode(r["text"], self.stoi)
        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(valid, dtype=torch.bool),
            torch.tensor(r["label"], dtype=torch.long),
        )


def collate(batch):
    """把样本列表堆成 ids[B,48] / valid[B,48] / labels[B]。"""
    import torch
    ids = torch.stack([b[0] for b in batch])
    valid = torch.stack([b[1] for b in batch])
    labels = torch.stack([b[2] for b in batch])
    return {"ids": ids, "valid": valid, "labels": labels}


def make_loaders(records, stoi, batch_size=32, seed=SEED):
    """为三集合各建一个 DataLoader。

    训练集每次用带种子的 generator 打乱（§4：各模型重置相同打乱生成器）；
    验证、测试不打乱。Windows 下调用方应保持 num_workers=0。
    """
    torch = _require_torch()
    from torch.utils.data import DataLoader

    loaders = {}
    for split in SPLIT_SIZES:
        ds = SentimentDataset(records, stoi, split)
        if split == "train":
            g = torch.Generator()
            g.manual_seed(seed)
            loaders[split] = DataLoader(
                ds, batch_size=batch_size, shuffle=True,
                generator=g, collate_fn=collate, num_workers=0,
            )
        else:
            loaders[split] = DataLoader(
                ds, batch_size=batch_size, shuffle=False,
                collate_fn=collate, num_workers=0,
            )
    return loaders


# ---- CLI：生成产物并打印统计 ----------------------------------------------
def _print_stats(stats):
    print("=== 清洗与划分统计 ===")
    for k, v in stats.items():
        print(f"{k:>24}: {v}")


if __name__ == "__main__":
    # 用法：python -I src/data.py            生成 splits.csv / vocab.json 并打印统计
    #      python -I src/data.py --dry-run  只统计不落盘
    write = "--dry-run" not in sys.argv[1:]
    records, stoi, stats = prepare(write=write)
    _print_stats(stats)
    print(f"\nsplits -> {SPLITS_CSV}")
    print(f"vocab  -> {VOCAB_JSON}  (V={len(stoi)})")
    if not write:
        print("[dry-run] 未写入文件")
