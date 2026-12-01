# C 模块交接文档（数据工程 + 两种基线）

给 B / D / E 看。目的：你不读 C 的源码也能把自己的部分接上去。
对应总体方案 §1、§2、§4。

---

## 1. 一句话概述

C 负责把原始评论 CSV 变成三个模型都能直接吃的定长整数批次，并提供 MLP、
TextCNN 两个对比基线。数据已清洗、划分、建好词表并落盘，接口已按方案 §2.3 固定。

---

## 2. 目录与文件

```
task2_C/
├─ src/
│  ├─ data.py          清洗 / 划分 / 建词表 / 编码 / DataLoader
│  ├─ baselines.py     MLP 与 TextCNN 两个基线模型
│  └─ selftest.py      假批次自测脚本（非交付物，验收用）
├─ data/
│  ├─ ChnSentiCorp_htl_all.csv  原始数据（A 提供）
│  ├─ splits.csv       1200 条样本：hash / label / split / text
│  └─ vocab.json       字符→id 映射，含 <pad>=0 <unk>=1
└─ report/
   └─ C_slides_P6-8.md C 的 PPT 第 6–8 页讲稿
```

交付物是 `data.py`、`baselines.py`、`splits.csv`、`vocab.json`、`C_slides_P6-8.md`。
`selftest.py` 是验收脚本，可交可不交。

---

## 3. 对外接口（最重要，B/D 必须对齐）

每个批次是一个 dict：

| 键 | 类型 | 含义 |
|---|---|---|
| `ids` | `long[B, 48]` | 字符 id，PAD 处为 0 |
| `valid` | `bool[B, 48]` | True=真实字符，False=PAD |
| `labels` | `long[B]` | 0=负，1=正 |

两个基线模型的调用签名：

```python
logits = model(ids, valid)   # -> float[B, 2]，训练时直接接 CrossEntropyLoss
```

**Transformer（B）请沿用同一签名**，并额外支持 `return_attention=True`
返回 `(logits, A[B,48,48])`，这样 D 的训练代码能对三个模型一视同仁。

---

## 4. D（训练集成）怎么用

```python
import sys; sys.path.insert(0, "src")
import data
from baselines import build_baseline

records, stoi, stats = data.prepare(write=False)   # 读本地 CSV，清洗+划分+建词表
loaders = data.make_loaders(records, stoi, batch_size=32, seed=42)
# loaders["train" | "val" | "test"]，每个产出上面的 {ids, valid, labels}

model = build_baseline("mlp", vocab_size=len(stoi))      # 或 "textcnn"
for batch in loaders["train"]:
    logits = model(batch["ids"], batch["valid"])          # [B,2]
    loss = F.cross_entropy(logits, batch["labels"])
    ...
```

说明：
- `prepare(write=False)` 不重写 `splits.csv` / `vocab.json`，只在内存生成。
  若想重新落盘产物，用 `python -I src/data.py`。
- 训练集 DataLoader 已用带种子 42 的 generator 打乱；验证、测试不打乱。
- Windows 下保持 `num_workers=0`（已内置）。
- Transformer 由 B 实现后，用 `build_baseline` 之外的方式构造即可，批次接口相同。

---

## 5. 关键常量（在 `data.py` 顶部，三模型须共用）

| 常量 | 值 | 含义 |
|---|---|---|
| `SEED` | 42 | 随机种子 |
| `MAX_LEN` | 48 | 定长字符数 |
| `HEAD_KEEP / TAIL_KEEP` | 24 / 24 | 超长保留前 24 + 后 24 |
| `PER_CLASS` | 600 | 每类抽样条数 |
| `SPLIT_SIZES` | 480 / 60 / 60 | 每类的 train/val/test |
| `PAD_ID / UNK_ID` | 0 / 1 | 保留 id |
| `EMBED_DIM`（baselines） | 32 | 字向量维度，与 Transformer 对齐 |

---

## 6. 已核验的数据事实（E 写结果页、A 写 data_check 可直接引用）

- 原始 7766 行，清洗后唯一样本 7765 条（删 1 条空文本；无非法标签、无同文异标签冲突）。
- 抽样后 1200 条：train 960 / val 120 / test 120，每个集合内正负各一半。
- 三集合文本哈希交集为 0（无数据泄漏）。
- 词表 V = 1736 ≤ 2000。
- 截断比例：train 74.6% / val 74.2% / test 78.3%（48 字上限偏短，评论普遍偏长）。
- 原始 CSV SHA-256：
  `1d414b9c65caf3a836abdb4efded621968502ad3338e1a9d885ae131c86083f0`

---

## 7. 怎么验收这个模块

无 torch 时，可重跑数据产物并看统计：
```
python -I src/data.py
```

有 torch 时，跑假批次自测（应全部打印 [PASS]）：
```
python -I src/selftest.py
```
它验证：编码形状与 PAD 屏蔽正确、两个模型输出 `[B,2]` 且可反向传播、
MLP 对字序不敏感、两模型对 PAD 补齐长度不敏感。

---

## 8. 两个需要全组知道的点

1. **接口已冻结**（§3）：B 的 Transformer、D 的训练循环都按 `ids/valid/labels`
   和 `forward(ids, valid)->logits[B,2]` 对齐，别各写各的。
2. **48 字上限偏短**，约 75% 评论被截断。这是方案定的配置，但 E 读热力图、
   C 讲 P6–8 时要如实提一句，以免答疑被问住。
