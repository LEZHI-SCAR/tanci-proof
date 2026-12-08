# -*- coding: utf-8 -*-
"""版心逐页细查：打印指定页区间内所有「窄栏」原文 + 容错解析出的回号候选。

用途
----
首联定位已经定死 28 个回目的页位，只剩 回10 / 回15 / 回28 / 回31 四处缺锚点。
版心（半叶级真值）是独立证据链，且在已确认的回目上与首联**逐页吻合**
（回1..回9、回14 差 0），故用它补齐缺口。

容错解析
--------
版心鱼尾不一定带「第」字（实测「笨三十回」「川十回」「第二於九回」），
且一栏鱼尾可能含「書名款 + 捲次 + 回次」三段，回次在**末段**；
页码（如「三十二」）不含「回」需排除。
故统一走 banxin_parse.parse_banxin。

用法
----
    python scan_banxin3.py 350 420
"""
import os
import sys
import json

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from search_couplet import index
from banxin_parse import parse_banxin

IDX = index()


def scan(lo=1, hi=1320, width=460):
    rows = []
    for p in range(lo, hi + 1):
        cols = IDX["pages"].get(str(p))
        if not cols:
            continue
        for i, c in enumerate(cols):
            w = c["x1"] - c["x0"]
            if w > width:
                continue
            t = (c.get("t") or "").strip()
            if not t:
                continue
            cands = sorted(parse_banxin(t))
            rows.append({"page": p, "col": i, "x0": c["x0"], "x1": c["x1"],
                         "y0": c["y0"], "y1": c["y1"], "text": t, "hui": cands})
    return rows


if __name__ == "__main__":
    a = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    b = int(sys.argv[2]) if len(sys.argv) > 2 else 1320
    w = int(sys.argv[3]) if len(sys.argv) > 3 else 460
    rows = scan(a, b, w)
    print("窄栏 %d 条（页 %d-%d）" % (len(rows), a, b))
    for r in rows:
        print("p%-5d c%-3d x[%6.0f,%6.0f] y[%5.0f,%5.0f] 回=%-12s %r"
              % (r["page"], r["col"], r["x0"], r["x1"], r["y0"], r["y1"],
                 ",".join(map(str, r["hui"])) if r["hui"] else "-", r["text"]))
