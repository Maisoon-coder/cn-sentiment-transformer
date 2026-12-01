# 任务二｜Transformer 编码器实现文本情感二分类

中文酒店评论（ChnSentiCorp_htl_all）情感二分类，对比 **MLP / TextCNN / Transformer** 三个模型，并对 Transformer 第 1 层唯一一个注意力头画出三张真实热力图。

> 本项目对应方案中的工程目录（§6）。**本 README 由 A 编写，命令由 D 在验收机器上试跑核对。**

---

## 1. 环境准备

### 1.1 运行环境

| 项 | 要求 |
|---|---|
| 操作系统 | Windows（PowerShell 或 CMD 均可），项目根目录下运行 |
| Python | **3.10**（`py -3.10` 启动器；若只有 3.13，请勿直接替换，见 1.3） |
| 依赖 | 纯 CPU，无需 CUDA |
| 磁盘 | 预训练权重 + 输出图约 10 MB 以内 |

### 1.2 安装依赖（只需一次）

```powershell
py -3.10 -m pip install -r requirements.txt
```

依赖版本由 **D 在验收机器上锁定**并写入 `requirements.txt`，请勿自行升级。若安装缓慢，可临时加国内源：

```powershell
py -3.10 -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 1.3 版本说明

`py -3.10` 是方案约定的启动方式。若本机没有 3.10，**不要**直接改成 `py -3.13` 跑完就算通过 —— 请先告知 D，由 D 确认 PyTorch 版本组合后统一更新本文件与 `requirements.txt`，否则三个模型的耗时对比不可比。

---

## 2. 两条运行命令

### 2.1 完整流程（预处理 → 训练三模型 → 出结果表 → 出三张图）

```powershell
py -3.10 run.py
```

> **先切到 UTF-8 代码页**，否则终端里的中文会变成乱码，录屏时尤其明显：
>
> ```powershell
> chcp 65001
> ```
>
> 或在当次会话里设 `$env:PYTHONIOENCODING="utf-8"`。

约 3–10 分钟（取决于 CPU），依次完成：

1. 读 `data/ChnSentiCorp_htl_all.csv`，清洗、按 seed=42 抽样 480/60/60 × 正负
2. 生成 `data/splits.csv`、`data/vocab.json`
3. 训练 MLP、TextCNN、Transformer，各最多 5 轮，按验证集 macro-F1 早停
4. 写 `outputs/metrics.csv`、`outputs/run.json`、`outputs/best_{model}.pt`
5. 用 Transformer 最佳权重生成 `outputs/attn_{pos,neg,turn}.png`

### 2.2 演示重放（不训练，仅用已有权重出预测与热力图）

```powershell
py -3.10 run.py --demo
```

读取 `outputs/best_transformer.pt`，对 `data/examples.csv` 三条演示句输出预测类别、正类概率和三张热力图。**约 5 秒**，供 E 录屏使用，无需重新训练。

> 若 `--demo` 报权重缺失，说明尚未跑过 2.1 或 `outputs/best_transformer.pt` 被删除。

---

## 3. 目录说明

```text
project/
├─ README.md                      ← 本文件（A）
├─ requirements.txt               D 锁定版本
├─ config.json                    D 保存 seed / 抽样配额 / 模型 / 计时配置
├─ run.py                         D 一键入口，支持 --demo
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
├─ outputs/                       D 与 B 的产物，可整目录删除后由 2.1 重建
└─ report/
   ├─ data_check.md               A 数据核查记录
   ├─ slides.pptx                 E 合并，14 页
   ├─ roles.md                    A 汇总分工与贡献
   └─ demo.mp4                    E 录制
```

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
py -3.10 -c "import hashlib;print(hashlib.sha256(open('data/ChnSentiCorp_htl_all.csv','rb').read()).hexdigest())"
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

### 5.1 三条全组约定（D1 冻结，勿单方面修改）

**① 坐标编号从 1 开始。** 热力图横纵轴、`examples.csv` 的 `focus_row` / `watch_cols`、PPT 里报的位置，全部按「序号＋字符」且序号从 1 起。若改用 0 起，须同步改 `examples.csv`、`visualize.py`、`data_check.md` 与 PPT 四处。

**② 标点是半角。** 文本经 NFKC 规范化后，**全角 `，` 变成半角 `,`**，`！？；：（）～` 同理，`…` 会变成三个点。所以转折句「虽然房间小，但是住得很舒服。」的第 6 列在图上显示为 `,`。台上说「第 6 列这个逗号」即可，不要念全角却指半角。详见 `report/data_check.md` §8。

**③ 演示句以 `examples.csv` 的 `text_norm` 列为准。** `text` 列是给人读的原句，`text_norm` 列是真正送进模型的字符串，两者仅在标点上可能不同。画图、核对、报数都用 `text_norm`。

## 6. 已知问题

| 现象 | 说明 |
|---|---|
| 截断比例高 | 抽样后 **74.9%** 的评论超过 48 字（训练 74.6% / 验证 74.2% / 测试 78.3%），模型只看到「前 24 + 后 24」，中间段落被丢弃。注意抽样后比原始全量的 73.0% 还高，原因是负类原句更长（见 `report/data_check.md` §4） |
| 原始标签含噪声 | 抽查 20 条中约 **10%** 标签不合理（中性攻略被判正、建议性文本被判负），已登记未修改。分集合抽查 40 条另发现 1 条明确错误：`楼很老,房间很大,服务不错.二楼的早茶不错.` 通篇正面却标负（见 §7） |
| 截断会拼接文本 | **1.3%（16/1200）** 的样本，尾部 24 字是酒店客服回复套话，与前半段的用户抱怨拼成一句自相矛盾的话。这是方法局限而非 bug（见 §7.2） |
| 类别不平衡 | 原始正负约 2.18:1，本组按正负各 600 平衡抽样，不做加权损失 |
| 控制台中文乱码 | Windows 默认代码页 GBK 与 UTF-8 输出冲突，运行前 `chcp 65001` 或设 `PYTHONIOENCODING=utf-8`。**E 录屏前必须先设** |
| `--demo` 无输出 | 检查 `outputs/best_transformer.pt` 是否存在 |

---

## 7. 验收对照

| 命令 | 期望结果 |
|---|---|
| `py -3.10 run.py` | 退出码 0；`outputs/metrics.csv` 3 行数据；`outputs/attn_pos.png` / `attn_neg.png` / `attn_turn.png` 三张；`run.json` 记录总耗时 ≤600 秒 |
| `py -3.10 run.py --demo` | 约 5 秒内打印三句预测与正类概率，并重写三张热力图 |
