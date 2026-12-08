# -*- coding: utf-8 -*-
"""用指定 RoBERTa 标点模型生成成品到指定路径（不覆盖正式成品）。

build_book4.py 的 stage_punct 目前把 BERT 路径硬编码为 models/punct_bert_p3.pt，
本脚本通过 monkeypatch 强制改用命令行指定的模型，从而可以：
  * 用新语料训练出的模型（punct_bert_p4.pt）出成品
  * 输出到探针路径，与正式成品对比后再决定是否覆盖

用法：
    python build_book4_probe.py <bert_model_path> <out_path>
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bert_infer
import build_book4

MODEL = os.path.abspath(sys.argv[1])
OUT = os.path.abspath(sys.argv[2])

_orig = bert_infer.BertPredictor


def _patched(path=None, device="cpu", **kw):
    # 无视内部硬编码，强制使用指定模型
    return _orig(path=MODEL, device=device, **kw)


bert_infer.BertPredictor = _patched

if __name__ == "__main__":
    print("探针模型: %s" % MODEL)
    print("探针输出: %s" % OUT)
    build_book4.stage_punct(None, out=OUT, backend="bert")
