# -*- coding: utf-8 -*-
"""src —— 按团队方案的模块划分（谁写哪个文件见 README「分工」表）。

    data.py         C：清洗、划分核对、编码成 ids/valid/labels、生成 vocab
    baselines.py    C：MLP 与 TextCNN
    attention.py    B：手写单头自注意力（带逐步注释，返回权重）
    encoder.py      B：位置编码 + 残差 + LayerNorm + FFN + 池化 + 分类头
    train_eval.py   D：训练、早停、选模、测试、计时
    visualize.py    B：从真实权重出热力图
"""
