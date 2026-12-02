# 任务二｜Transformer 编码器实现文本情感二分类

中文酒店评论（ChnSentiCorp_htl_all）情感二分类，对比 **MLP / TextCNN / Transformer** 三个模型，并对 Transformer 第 1 层唯一一个注意力头画出三张真实热力图。

> 本 README 由 **A** 编写，**D** 在验收机器上试跑并修正了环境与命令四处（见 §1.3、§2.3、§6），其余文字保持 A 的原稿。
> 当前状态：A、C、D 的交付物已齐并可跑通；B 的 `attention.py` / `encoder.py` / `visualize.py` 待交付。

---

## 0. 快速开始

```bash
git clone git@github.com:Maisoon-coder/cn-sentiment-transformer.git
cd cn-sentiment-transformer
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe run.py
```

- 仓库**已包含数据**（`data/`，3 MB），无需另行下载，也不用核对哈希；
- 需要 **Python 3.10–3.13**：3.14 在 PyPI 上还没有对应的 torch 轮子；
- 全程 CPU，两个基线约 7 秒、三模型约 25 秒，远低于 600 秒验收线；
- 想先看结论而不跑代码：`report/error_cases.md`、`report/repro_check.md`、`docs/D_验收记录.md`。

---

## 1. 环境准备

### 1.1 运行环境

| 项 | 要求 |
|---|---|
| 操作系统 | Windows（PowerShell 或 CMD 均可），**项目根目录**下运行 |
| Python | **3.12**（项目自带的 `.venv`；见 1.3 为什么不是 3.10） |
| 依赖 | 纯 CPU，无需 CUDA |
| 磁盘 | 预训练权重 + 输出图约 10 MB 以内 |

### 1.2 安装依赖（只需一次）

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

依赖版本已由 **D 在验收机器上锁定**并写入 `requirements.txt`，请勿自行升级。若安装缓慢，可临时加国内源：

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 1.3 版本说明（D 修正）

方案原本写的是 `py -3.10`，但**本机没有 3.10，且系统默认的 3.14 在 PyPI 上没有对应的 torch 轮子**（`cp314` 缺失，装不上）。因此用 uv 自带的 3.12 建了项目内虚拟环境 `.venv`，所有命令统一写成：

```powershell
.venv\Scripts\python.exe <脚本>
```

**不要直接敲 `python`**——那会落到系统的 3.14 上，报 `No module named torch`。三个模型的耗时对比仍可比，因为三者跑在同一个解释器、同一台机器、同样的 2 线程上（见 §5）。

已安装版本：`torch 2.15.0+cpu`、`numpy 2.5.5`、`matplotlib 3.11.2`、`pytest 9.2.0`。

---

## 2. 两条运行命令

### 2.1 完整流程（预处理 → 训练三模型 → 出结果表 → 出三张图）

```powershell
chcp 65001
.venv\Scripts\python.exe run.py
```

> **先切 UTF-8 代码页**，否则终端中文乱码，录屏尤其明显；或在当次会话设 `$env:PYTHONIOENCODING="utf-8"`。

实际耗时 **不到 1 分钟**（D 实测：两个基线约 6.5 秒，加上 Transformer 约 25 秒），依次完成：

1. 读 `data/ChnSentiCorp_htl_all.csv`，清洗、按 seed=42 抽样 480/60/60 × 正负
2. 生成 `data/splits.csv`、`data/vocab.json`
3. 训练 MLP、TextCNN、Transformer，各最多 5 轮，按验证集 macro-F1 早停
4. 写 `outputs/metrics.csv`、`outputs/run.json`、`outputs/best_{model}.pt`、`outputs/preds_{model}.csv`
5. 用 Transformer 最佳权重生成 `outputs/attn_{pos,neg,turn}.png`（**待 B 的 `visualize.py` 交付**）

### 2.2 演示重放（不训练，仅用已有权重出预测与热力图）

```powershell
.venv\Scripts\python.exe run.py --demo
```

读取 `outputs/best_transformer.pt`，对 `data/examples.csv` 三条演示句输出预测类别、正类概率和三张热力图，约 5 秒，供 E 录屏使用。

> 目前 `--demo` 会提示「B 的 `src/visualize.py` 还没到」；等 B 交付后自动可用。
> 在此之前，三句的实测预测见 `report/demo_sentences_check.md`（D 已用 MLP/TextCNN 跑过）。

### 2.3 只跑部分模型 / 改轮数（D 补充）

```powershell
.venv\Scripts\python.exe run.py --models mlp textcnn        # B 未交付时
.venv\Scripts\python.exe run.py --models mlp textcnn --epochs 10
.venv\Scripts\python.exe run.py --quick                     # 只跑 1 轮，通链路
```

---

## 3. 目录说明

```text
project/
├─ README.md                      ← 本文件（A 原稿 + D 修正）
├─ requirements.txt               D 锁定版本
├─ config.py                      D 唯一参数入口（= 方案里 config.json 的代码形态）
├─ utils.py                       D 固定种子 / 计时 / 评估 / 参数量 / 日志
├─ run.py                         D 一键入口，支持 --models / --epochs / --demo / --quick
├─ data/
│  ├─ ChnSentiCorp_htl_all.csv    原始文件（A 获取并核对，勿修改）
│  ├─ examples.csv                A 冻结的三条演示句 + 人工预期
│  ├─ splits.csv                  C 生成的样本哈希 / 文本 / 标签 / 所属集合
│  └─ vocab.json                  C 由训练集生成的字符→整数映射
├─ src/
│  ├─ data.py                     C
│  ├─ baselines.py                C
│  ├─ attention.py                B
│  ├─ encoder.py                  B
│  ├─ train_eval.py               D
│  └─ visualize.py                B
├─ tests/                         D 单元测试（16 项：底座 9 + 接口 7）
├─ scripts/                       D 环境自检 / 错例分析 / 演示句核查 / 复现验证
├─ outputs/                       D 与 B 的产物，可整目录删除后由 2.1 重建
├─ report/                        data_check、roles、error_cases、demo_sentences_check、slides、demo.mp4
└─ docs/                          config-spec、验收记录、各人交接文档
```

> 说明：方案里写的 `config.json`，实现上是 `config.py`（代码）+ `outputs/run.json`（运行时快照，含 env、argv、全部参数）。
> 这样参数只有一处定义，不会出现"两份配置对不上"。

---

## 4. 数据出处

| 项 | 内容 |
|---|---|
| 数据集 | **ChnSentiCorp_htl_all**（中文酒店评论情感二分类） |
| 发布方 | SophonPlus / ChineseNlpCorpus |
| 文件页 | https://github.com/SophonPlus/ChineseNlpCorpus/blob/master/datasets/ChnSentiCorp_htl_all/ChnSentiCorp_htl_all.csv |
| 数据说明 | https://raw.githubusercontent.com/SophonPlus/ChineseNlpCorpus/master/datasets/ChnSentiCorp_htl_all/intro.ipynb |
| 文件大小 | 2,904,858 字节（≈2.77 MiB） |
| 字段 | `label`（1 正 / 0 负）、`review`（评论文本） |
| 原始规模 | 7,766 条 = 正 5,322 + 负 2,444 |
| 清洗后 | 7,765 条 = 正 5,322 + 负 2,443（删 1 条空文本） |
| 抽样 | 1,200 条 = 训练 960 / 验证 120 / 测试 120，每集合正负各半 |
| 词表 | V = 1,736（普通字符 1,734 + PAD + UNK） |
| **SHA-256** | `1d414b9c65caf3a836abdb4efded621968502ad3338e1a9d885ae131c86083f0` |

**获取说明**：`raw.githubusercontent.com` 在部分网络下会报 SSL `UNEXPECTED_EOF_WHILE_READING` 而中断，可改用同源镜像取同一文件：

```powershell
# 校验下载结果（应与上表 SHA-256 一致）
.venv\Scripts\python.exe -c "import hashlib;print(hashlib.sha256(open('data/ChnSentiCorp_htl_all.csv','rb').read()).hexdigest())"
```

镜像地址：`https://cdn.jsdelivr.net/gh/SophonPlus/ChineseNlpCorpus@master/datasets/ChnSentiCorp_htl_all/ChnSentiCorp_htl_all.csv`

**全组必须使用同一哈希的文件**；若哈希不符，先停下，不要继续训练（划分不可比）。

---

## 5. 复现约定

- 随机种子统一 **42**（Python / NumPy / PyTorch / DataLoader generator 各自设置）
- Windows 下 `num_workers=0`
- CPU 线程数统一 **2**（`torch.set_num_threads(2)`），计时期间不跑其他任务
- 三个模型共享：数据清单、词表、长度 48、Embedding 32、同一份初始字向量副本、交叉熵、Adam(lr=0.001)、batch=32、最多 5 轮
- 选模：每轮验证，按验证集 macro-F1 取最佳；连续 2 轮无严格提升即早停，并列取较早轮
- 同机重跑时先核对 `splits.csv` 与 `vocab.json`，再核对最佳轮次与测试预测；计时可随负载浮动

**已实测的证据**（D，`scripts/repro_check.py`）：同一台机器连跑两次，`metrics.csv` 的指标列完全一致、`preds_*.csv` 与 `best_*.pt` **逐字节一致**（SHA-256 相同）。耗时列浮动属正常。

### 5.1 三条全组约定（D1 冻结，勿单方面修改）

**① 坐标编号从 1 开始。** 热力图横纵轴、`examples.csv` 的 `focus_row` / `watch_cols`、PPT 里报的位置，全部按「序号＋字符」且序号从 1 起。若改用 0 起，须同步改 `examples.csv`、`visualize.py`、`data_check.md` 与 PPT 四处。

**② 标点是半角。** 文本经 NFKC 规范化后，**全角 `，` 变成半角 `,`**，`！？；：（）～` 同理，`…` 会变成三个点。所以转折句「虽然房间小，但是住得很舒服。」的第 6 列在图上显示为 `,`。台上说「第 6 列这个逗号」即可，不要念全角却指半角。详见 `report/data_check.md` §8。

**③ 演示句以 `examples.csv` 的 `text_norm` 列为准。** `text` 列是给人读的原句，`text_norm` 列是真正送进模型的字符串，两者仅在标点上可能不同。画图、核对、报数都用 `text_norm`。

---

## 6. 已知问题

| 现象 | 说明 |
|---|---|
| 截断比例高 | 抽样后 **74.9%** 的评论超过 48 字（训练 74.6% / 验证 74.2% / 测试 78.3%），模型只看到「前 24 + 后 24」，中间段落被丢弃。抽样后比原始全量 73.0% 还高，原因是负类原句更长（见 `report/data_check.md` §4） |
| 原始标签含噪声 | 抽查 20 条中约 **10%** 标签不合理；分集合抽查另发现 1 条明确错误：`楼很老,房间很大,服务不错.二楼的早茶不错.` 通篇正面却标负（见 §7） |
| 截断会拼接文本 | **1.3%（16/1200）** 的样本，尾部 24 字是酒店客服回复套话，与前半段用户抱怨拼成自相矛盾的一句。方法局限，非 bug（见 §7.2） |
| 类别不平衡 | 原始正负约 2.18:1，本组按正负各 600 平衡抽样，不做加权损失 |
| 控制台中文乱码 | Windows 默认 GBK 与 UTF-8 冲突，运行前 `chcp 65001` 或设 `PYTHONIOENCODING=utf-8`。**E 录屏前必须先设** |
| `--demo` 无输出 | ① `outputs/best_transformer.pt` 是否存在；② **B 的 `src/visualize.py` 是否已交付**（当前未交付） |
| 直接敲 `python` 报错 | 系统 Python 是 3.14，没有 torch。必须用 `.venv\Scripts\python.exe`（见 1.3） |

---

## 7. 验收对照（D 实测）

| 命令 | 期望结果 | 状态 |
|---|---|---|
| `.venv\Scripts\python.exe run.py` | 退出码 0；`outputs/metrics.csv` 三模型各一行；`run.json` 记录总耗时 ≤600 秒 | ✅ 三模型 9.3 s |
| `run.py --demo` | 5 秒内打印三句预测与正类概率，并写出 `attn_{pos,neg,turn}.png` | ✅ 三张图已出，诊断 PAD 列=0、行和误差 1e-7 |
| `.venv\Scripts\python.exe -m pytest -q` | 24 passed（底座 9 + 接口 7 + B 模块 8） | ✅ |
| `.venv\Scripts\python.exe scripts\check_env.py` | 种子可复现 OK，写 `outputs/env_check.txt` | ✅ |
| `.venv\Scripts\python.exe scripts\repro_check.py` | 两次运行指标/预测/权重逐字节一致（三模型） | ✅ 7/7 PASS |
| `.venv\Scripts\python.exe scripts\error_analysis.py` | 生成 `report/error_cases.md`（三模型） | ✅ |
| `.venv\Scripts\python.exe scripts\demo_check.py` | 生成 `report/demo_sentences_check.md`，三句无泄漏 | ✅ |
| `.venv\Scripts\python.exe -I src\selftest_B.py` | B 的独立自测全部 PASS | ✅ 30 项全过 |

---

## 8. 当前实测结果（5 轮上限，与 `outputs/metrics.csv` 一致）

| 模型 | 参数量 | 实跑轮 | 测试答对 | 测试 acc | 测试 macro-F1 | 耗时 |
|---|---:|---:|---:|---:|---:|---:|
| MLP | 56,674 | 5 | 77/120 | 0.6417 | 0.6410 | 1.2 s |
| TextCNN | 63,378 | 5 | 79/120 | 0.6583 | 0.6554 | 2.9 s |
| **Transformer** | **64,162** | 5 | **76/120** | **0.6333** | **0.6332** | 3.4 s |

- 参数量口径：`32 × V + 8,610`，V=1,736 → **64,162**（方案上限 72,610），与 B 的 `HANDOFF_B.md` §3 逐项一致
- 验收线：三模型首轮合计 **1.5 s**（线 100 s）、全流程 **9.3 s**（线 600 s）
- 错例与切片分析见 `report/error_cases.md`：**含转折句的 26 条测试样本，三个模型都只有 46–50%**
- 三张热力图怎么讲见 `report/heatmap_reading_guide.md`（含实测权重与两处"预期 vs 实图"差异）

---

## 9. 分工

见 `report/roles.md`（A 维护，彩排后按实际工作更新贡献占比，合计必须 100%）。
