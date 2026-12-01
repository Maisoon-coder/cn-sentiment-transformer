# -*- coding: utf-8 -*-
"""config.py —— 全项目唯一参数入口。

口径来源：`任务二-总体方案与五人分工.md` §1–§4（团队方案 v1）。
凡是与本文件不一致的 PPT 数字，一律以本文件为准；改参数要同步改
`docs/config-spec.md` 并在其「变更记录」加一行，同时通知 B（原理）、C（数据）、E（结果）。

设计要点：
- 规模刻意做小（32 维 / 1 层 / 1 头 / 48 字 / 960 条训练），是为了满足
  「CPU 10 分钟内训完」并留出彩排和演示余量，不是能力上限；
- 三个模型共用同一词表、同一 32 维 embedding、同一切分——这是公平对比的前提；
- 数据接口（ids/valid/labels）与注意力导出接口（return_attention）在此写死，
  B、C、D 三人按同一份契约开发，谁也不用猜对方返回什么。

用法：
    from config import CFG
    CFG.data.max_len        -> 48
    CFG.model.embed_dim     -> 32
    CFG.train.seed          -> 42
    CFG.to_dict()           -> 写入 outputs/run.json 的纯字典
"""

from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Dict, Tuple

# 项目根目录：config.py 所在目录。相对路径一律相对它解析。
ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class DataConfig:
    """数据契约。对应团队方案 §1–§2，任何字段改动都要通知 C（数据）与 E（结果）。"""

    # ---- 文件位置 ----
    data_dir: str = "data"
    raw_csv: str = "ChnSentiCorp_htl_all.csv"  # 原始酒店评论（review,label）
    split_csv: str = "splits.csv"              # C 产出的划分清单：hash,text,label,split
    vocab_json: str = "vocab.json"             # C 产出的字符→整数映射
    examples_csv: str = "examples.csv"         # A 冻结的三条演示句 + 人工预期

    # ---- 原始 CSV 字段名 ----
    raw_text_col: str = "review"
    raw_label_col: str = "label"  # 1 正、0 负

    # ---- 标签：0=负，1=正（必须是 0/1，交叉熵只认这个）----
    num_classes: int = 2
    label_names: Tuple[str, ...] = ("负面", "正面")

    # ---- 分词：字符级。不依赖 jieba，热力图刻度能直接指回原句 ----
    tokenizer: str = "char"

    # ---- 词表：只用训练集可见字符，频次降序、同频按字符序；PAD=0、UNK=1 ----
    max_vocab: int = 1998   # 普通字符上限，加 PAD/UNK 后 V ≤ 2000
    pad_token: str = "<pad>"
    unk_token: str = "<unk>"
    pad_id: int = 0
    unk_id: int = 1

    # ---- 序列：最长 48 字；超长保留前 24 + 后 24（兼顾开头与结尾评价）----
    max_len: int = 48
    truncate_mode: str = "head_tail"  # head_tail / head_only
    truncate_head: int = 24
    truncate_tail: int = 24

    # ---- 划分配额（C 按此产出，D 在 data.py 里逐项断言，数量不符直接报错）----
    n_train: int = 960
    n_val: int = 120
    n_test: int = 120
    assert_counts: bool = True  # 严格核对，防止"少了几条还照样训"

    # ---- DataLoader：Windows 下 num_workers>0 易踩坑，统一 0 ----
    batch_size: int = 32
    num_workers: int = 0

    def path(self, name: str) -> Path:
        return ROOT / self.data_dir / name

    @property
    def raw_csv_path(self) -> Path:
        return self.path(self.raw_csv)

    @property
    def split_csv_path(self) -> Path:
        return self.path(self.split_csv)

    @property
    def vocab_path(self) -> Path:
        return self.path(self.vocab_json)

    @property
    def examples_path(self) -> Path:
        return self.path(self.examples_csv)


@dataclass(frozen=True)
class ModelConfig:
    """三个模型共用口径。对应团队方案 §3–§4。

    参数核算（PPT P5 直接引用，务必与本文件一致）：
      Embedding          32 × V          ≤ 64,000（V ≤ 2,000）
      Q/K/V/输出 四个投影  4 × (32×32+32)  = 4,224
      FFN 32→64→32       (32×64+64)+(64×32+32) = 4,192
      两处 LayerNorm      2 × 2×32        = 128
      分类头 Linear(32,2) 32×2+2          = 66
      位置编码（正弦，固定）不复用参数       = 0
      合计 = 32V + 8,610 ≤ 72,610 < 1M ✓
    """

    # ---- 共享 ----
    vocab_size: int = 2000  # 运行时以 vocab.json 的真实大小为准
    embed_dim: int = 32
    dropout: float = 0.0  # 团队方案定为 0：便于对照代码、手算与热力图
    num_classes: int = 2

    # ---- Transformer（主模型）----
    pos_encoding: str = "sinusoidal"  # 固定正弦，无可学习参数
    max_positions: int = 512
    num_layers: int = 1
    num_heads: int = 1  # 单头：一行软编码讲完，也便于与官方 API 做数值对照
    ffn_dim: int = 64
    attn_dropout: float = 0.0
    pooling: str = "mean"  # 按 valid 求和 / 有效字数，不用 CLS
    add_residual: bool = True
    layernorm: bool = True

    # ---- MLP（对比模型）----
    mlp_hidden: int = 32  # 32→32→2

    # ---- TextCNN（对比模型）----
    cnn_kernel_sizes: Tuple[int, ...] = (3, 5, 7)  # 团队方案 §4
    cnn_num_filters: int = 16

    def __post_init__(self) -> None:
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(
                f"embed_dim({self.embed_dim}) 必须能被 num_heads({self.num_heads}) 整除"
            )


@dataclass(frozen=True)
class TrainConfig:
    """训练与验收。对应团队方案 §1（CPU 预算）、§4（公平对比）、§6（复现）。"""

    # ---- 复现：统一 seed=42；DataLoader 单独传 generator ----
    seed: int = 42
    deterministic: bool = True  # torch.use_deterministic_algorithms
    num_threads: int = 2        # 统一 CPU 线程数，否则计时不可比

    # ---- 优化：三者完全一致 ----
    lr: float = 1e-3
    weight_decay: float = 0.0  # 团队方案未启用
    batch_size: int = 32
    epochs: int = 5       # 上限 5 轮
    patience: int = 2     # 连续 2 轮验证 macro-F1 无严格提升即早停，并列取较早轮
    grad_clip: float = 1.0
    select_by: str = "f1_macro"  # 选模指标：验证集 macro-F1

    # ---- 设备 ----
    device: str = "cpu"  # 团队方案要求纯 CPU；写死是为了防止有人偷偷上 GPU 导致结果不可比

    # ---- 验收线（团队方案 §1 "D 的验收线"）----
    first_round_budget_sec: int = 100  # 三模型各跑一轮，训练+验证合计应 ≤ 100 秒
    time_budget_sec: int = 600         # 全流程（三模型训练+验证+测试）≤ 600 秒

    # ---- 输出目录（团队方案用 outputs/）----
    out_dir: str = "outputs"

    @property
    def out_path(self) -> Path:
        return ROOT / self.out_dir


@dataclass(frozen=True)
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @property
    def out_dir(self) -> Path:
        return self.train.out_path

    def ensure_dirs(self) -> None:
        """建齐运行期需要的目录。"""
        for d in (self.data.data_dir, self.train.out_dir):
            (ROOT / d).mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["root"] = str(ROOT)
        return d

    # ---- 数据接口契约（B/C/D 共用，改这里要通知三人）----
    @property
    def batch_keys(self) -> Dict[str, str]:
        return {
            "ids": "long[B, L]   字符 id，右侧补 PAD",
            "valid": "bool[B, L] True 表示真实字符",
            "labels": "long[B]    0=负 1=正",
        }

    @property
    def attn_key(self) -> str:
        return "return_attention"  # True 时模型返回 (logits[B,2], attn[B,L,L])


# 全局唯一配置实例
CFG = Config()

PAD_ID = CFG.data.pad_id
UNK_ID = CFG.data.unk_id
NUM_CLASSES = CFG.data.num_classes
LABEL_NAMES = CFG.data.label_names
MAX_LEN = CFG.data.max_len

# 三模型名单：输出文件与指标表统一用这三个名字
MODEL_NAMES = ("mlp", "textcnn", "transformer")


if __name__ == "__main__":
    import json

    CFG.ensure_dirs()
    print("项目根目录:", ROOT)
    print(json.dumps(CFG.to_dict(), ensure_ascii=False, indent=2))
    print("\n[与团队方案对齐自查]")
    checks = [
        ("max_len", CFG.data.max_len, 48),
        ("embed_dim", CFG.model.embed_dim, 32),
        ("num_layers", CFG.model.num_layers, 1),
        ("num_heads", CFG.model.num_heads, 1),
        ("ffn_dim", CFG.model.ffn_dim, 64),
        ("dropout", CFG.model.dropout, 0.0),
        ("max_vocab", CFG.data.max_vocab, 1998),
        ("n_train/val/test", (CFG.data.n_train, CFG.data.n_val, CFG.data.n_test), (960, 120, 120)),
        ("epochs", CFG.train.epochs, 5),
        ("seed", CFG.train.seed, 42),
    ]
    ok = True
    for name, got, want in checks:
        flag = "OK" if got == want else "MISMATCH"
        ok &= got == want
        print(f"  {name:18} = {got!s:12} 期望 {want!s:12} {flag}")

    # 参数量上限核算：32V + 8610 ≤ 72610
    v = CFG.model.vocab_size
    total = 32 * v + 8610
    print(f"\n  参数量预估 = 32×{v} + 8610 = {total:,}  {'OK' if total <= 72610 else '超预算'}")
    print("\n结论:", "全部对齐" if ok else "存在不一致，先改 config.py 再开工")
