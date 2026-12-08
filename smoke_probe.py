# -*- coding: utf-8 -*-
"""小样本冒烟测试：用 p4 模型跑前 N 页，验证探针链路与标点分布。

不触碰正式成品与底稿，只写临时文件。
"""
import sys, os, json, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bert_infer
import build_book4

MODEL = os.path.abspath(sys.argv[1])
N = int(sys.argv[2]) if len(sys.argv) > 2 else 20
TMP_BASE = os.path.join(build_book4.BASE, "work", "_smoke_base.json")
TMP_OUT = os.path.join(build_book4.BASE, "work", "_smoke_out.txt")

_orig = bert_infer.BertPredictor


def _patched(path=None, device="cpu", **kw):
    return _orig(path=MODEL, device=device, **kw)


bert_infer.BertPredictor = _patched

d = json.load(open(build_book4.BASE_JSON, encoding="utf-8"))
pages = d["pages"][:N]
json.dump({"pages": pages}, open(TMP_BASE, "w", encoding="utf-8"), ensure_ascii=False)

build_book4.BASE_JSON = TMP_BASE
build_book4.stage_punct(None, out=TMP_OUT, backend="bert")

t = open(TMP_OUT, encoding="utf-8").read()
c = collections.Counter(ch for ch in t if ch in "，。？！")
tot = sum(c.values())
print("=== 冒烟结果 (%d 页, %d 字) ===" % (N, len(t)))
for k, v in c.most_common():
    print("  %s %5d  %.1f%%" % (k, v, v * 100.0 / max(1, tot)))
print("逗号 %.1f%% / 句号 %.1f%%" % (c["，"] * 100.0 / max(1, tot), c["。"] * 100.0 / max(1, tot)))
