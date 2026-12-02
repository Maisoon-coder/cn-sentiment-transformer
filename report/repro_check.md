# 复现性验证报告

> 生成：2026-12-02 17:58　|　脚本：`scripts/repro_check.py`
> 条件：同一台机器、同一份代码与数据、seed=42、最多 5 轮、模型 mlp, textcnn, transformer

**结论：PASS —— 两次运行结果一致，可复现**

| 检查项 | 结果 | 详情 |
| --- | :---: | --- |
| `metrics.csv 指标列（排除耗时）` | ✅ | 完全一致 |
| `preds_mlp.csv` | ✅ | SHA-256 前 16 位 056e211d061af408…（两次相同） |
| `best_mlp.pt` | ✅ | SHA-256 前 16 位 47cff6232875a99e…（两次相同） |
| `preds_textcnn.csv` | ✅ | SHA-256 前 16 位 af5999dd625983d6…（两次相同） |
| `best_textcnn.pt` | ✅ | SHA-256 前 16 位 62eb37cc1f4132bf…（两次相同） |
| `preds_transformer.csv` | ✅ | SHA-256 前 16 位 04bf9e5440a626cb…（两次相同） |
| `best_transformer.pt` | ✅ | SHA-256 前 16 位 cc4d3b42002a1053…（两次相同） |

## 两次运行耗时

| 运行 | 墙钟秒数 |
| --- | ---: |
| 第 1 次 | 15.2 |
| 第 2 次 | 8.9 |

## 指标（第 2 次运行）

| model | seed | vocab_size | n_params | epochs_cap | epochs_run | best_epoch | val_acc | val_f1 | test_correct | n_test | test_acc | test_f1 | ckpt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mlp | 42 | 1736 | 56674 | 5 | 5 | 5 | 0.6333 | 0.6333 | 77 | 120 | 0.6417 | 0.641 | outputs\best_mlp.pt |
| textcnn | 42 | 1736 | 63378 | 5 | 5 | 5 | 0.7417 | 0.7386 | 79 | 120 | 0.6583 | 0.6554 | outputs\best_textcnn.pt |
| transformer | 42 | 1736 | 64162 | 5 | 5 | 5 | 0.7083 | 0.7082 | 76 | 120 | 0.6333 | 0.6332 | outputs\best_transformer.pt |

## 口径说明

- **为什么剔除耗时列**：`train_sec` 等受系统负载影响，两次不可能完全相同；它不是结果的一部分。
- **为什么比权重文件**：权重逐字节相同，等价于两次训练走了完全相同的数值路径，
  这是「固定随机种子 + 确定性算子」最硬的证据，比准确率相同更强。
- **本机之外的机器**：不同 CPU/线程数下浮点累加顺序可能变化，权重不一定逐字节相同；
  换机器重跑请以「指标一致」为准，并在报告里注明机器与线程数。
