# -*- coding: utf-8 -*-
"""在《筆生花》真实页面上测试神经网络标点（无标准答案，看输出合理性）。

检验三件事：
  1. 模型在弹词文本上的输出分布是否合理（逗号/句号比例）
  2. 韵文段内是否呈现「，。」交替的弹词体例
  3. 几何断句 + 模型标点的组合是否读起来通顺
"""
import os, sys, json, re, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import numpy as np
import make_final as M
import pagekind
import build_book3 as B
import nn_infer
from variantfix import VariantFixer


def main():
    pred = nn_infer.NNPredictor()
    print("模型:", "OK" if pred.ok else "不可用")
    if not pred.ok:
        return
    fixer = VariantFixer()
    pages = [int(x) for x in (sys.argv[1:] or ["300", "301", "302", "500"])]
    for p in pages:
        r = B.process_page(p, pred, fixer)
        if not r:
            print("p%d 空" % p); continue
        print("\n===== p%d  单元 %d =====" % (p, len(r)))
        dist = collections.Counter(pu for _, pu in r)
        print("标点分布:", dict(dist))
        for t, pu in r[:26]:
            print("   %-30s %s" % (t[:30], pu))
        # 韵文交替检查：连续的 7 字单元
        run = []
        for t, pu in r:
            if len(t) == 7:
                run.append(pu)
            else:
                if len(run) >= 4:
                    print("   [韵文段]", "".join(run))
                run = []
        if len(run) >= 4:
            print("   [韵文段]", "".join(run))


if __name__ == "__main__":
    main()
