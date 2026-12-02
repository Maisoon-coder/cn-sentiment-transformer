# B 模块交接文档（手写自注意力 + 单层编码器 + 热力图可视化）

给 D / E / A 看。目的：D 不必翻 B 源码即可把 Transformer 接入 `train_eval.py` 和 `run.py`，E 可直接按本说明核对三张热力图与 `examples.csv`。
对应总体方案 §2.3、§3、§5、§6。

---

## 1. 交付文件清单

```text
project/
├─ HANDOFF_B.md                本交接说明
├─ src/
│  ├─ attention.py             手写单头双向自注意力（核心 6 行与方案 §3 / P9 逐行对应）
│  ├─ encoder.py               固定正弦位置编码 + 1 层 1 头编码器 + 有效均值池化 + 分类头
│  ├─ visualize.py             读取最佳权重与 examples.csv，做诊断并绘制三张公共色标热力图
│  └─ selftest_B.py            B 的独立自测与跨模块咬合验收脚本
└─ report/
   └─ B_slides_P3-5.md         B 的 PPT 第 3–5 页讲稿与答疑要点
```

> 说明：`outputs/attn_{pos,neg,turn}.png` 的正式三张图须等 D 训练产出 `outputs/best_transformer.pt` 后生成。当前仅在 `outputs/preview/` 下生成了带 `[未训练自测权重]` 标记的预览图用于验证字体、排版与坐标，正式目录 `outputs/` 保持干净。

---

## 2. D（训练与集成）怎么接入

### 2.1 构造模型与共享初始字向量

`TransformerClassifier` 与 C 的 `MeanPoolMLP` / `TextCNN` 保持完全一致的接口与属性名 `self.embed`：

```python
import sys; sys.path.insert(0, "src")
from encoder import build_transformer

model = build_transformer(vocab_size=len(stoi))   # 默认 embed_dim=32, ffn_dim=64, max_len=48, num_classes=2

# §4 公平对比：三个模型共享同一份初始字向量副本（各自独立训练）
with torch.no_grad():
    model.embed.weight.copy_(shared_init_embed)
```

### 2.2 训练与验证前向（与 MLP / TextCNN 完全一致）

```python
logits = model(batch["ids"], batch["valid"])                 # -> float[B, 2]，直接接 CrossEntropyLoss
logits, weights = model(batch["ids"], batch["valid"], return_attention=True)  # -> (float[B,2], float[B,48,48])
```

### 2.3 在 `run.py` / `run.py --demo` 中一行出图

D 保存最佳权重到 `outputs/best_transformer.pt`（`torch.save(model.state_dict(), path)` 或 `{"model_state_dict": ...}` 均兼容）后，直接调用：

```python
from visualize import run_demo

payload = run_demo(
    weights_path="outputs/best_transformer.pt",
    vocab_path="data/vocab.json",
    examples_path="data/examples.csv",
    out_dir="outputs",
)
```

该函数会自动：
1. 将模型设为 `eval()` 并关闭梯度；
2. 对 `examples.csv` 三句（按 `text_norm` 列）执行前向推理与 §5 诊断（PAD 列为 0、有效行和≈1）；
3. 用公共色标 `[0, global_vmax]` 输出 `outputs/attn_pos.png`、`outputs/attn_neg.png`、`outputs/attn_turn.png`；
4. 打印三句的预测类别、`P(正)`、关注行 Top-1 / Top-2，以及转折改写对照句「虽然住得很舒服，但是房间太小了。」的补充观察。

> 提醒 D：在 Windows PowerShell 运行 `run.py` 前请先执行 `chcp 65001`（或设 `$env:PYTHONIOENCODING="utf-8"`），防止控制台中文乱码。

---

## 3. 参数量核对（与方案 §3、`data_check.md` §5 逐个一致）

| 组件 | 计算式 | `V = 1736` 时参数量 |
|---|---|---:|
| `embed` | `32 × V` | 55,552 |
| `pos_enc`（固定正弦） | `0` | 0 |
| `attn`（Q / K / V / Out） | `4 × (32×32 + 32)` | 4,224 |
| `ffn`（32→64→32） | `(32×64+64) + (64×32+32)` | 4,192 |
| `norm1` + `norm2` | `2 × (32 + 32)` | 128 |
| `fc`（分类头） | `32 × 2 + 2` | 66 |
| **总计** | **`32V + 8,610`** | **64,162** |

---

## 4. 三条全组约定核对（README §5.1）

- **① 坐标从 1 开始**：热力图横纵轴均标为 `1这`、`2家` … `9服`、`6净`、`13服`，蓝框精确高亮 `examples.csv` 的 `focus_row`。
- **② 标点为半角**：转折句第 6 列在图上显示为 `6,`（NFKC 规范化后的半角逗号）。
- **③ 以 `text_norm` 为准**：`visualize.py` 优先读取 `examples.csv` 的 `text_norm` 列编码与标轴。

---

## 5. 验收命令

```powershell
# B 的全部独立验收 + 与 C/A 产物的跨模块咬合测试（应全部打印 [PASS]）
python -I src/selftest_B.py

# 等 D 产出最佳权重后，正式生成三张热力图
python src/visualize.py --weights outputs/best_transformer.pt
```
