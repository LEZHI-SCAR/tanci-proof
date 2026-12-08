# -*- coding: utf-8 -*-
"""版心回次逐页扫描（带原文），用于确定回界。

关键：版心窄栏是**半叶级**真值，一条窄栏 = 一个半叶。
回界 = 版心回数从 N 变 N+1 的那个半叶所在的页。
"""
import os, sys, json, re
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from search_couplet import index

IDX = index()
RE_SHU = re.compile(r"[生華华筆笔花像繡绣]")
RE_HUI = re.compile(r"第([0-9一二三四五六七八九十百零兩两]+)回")

CN = "零一二三四五六七八九"
CONF = {"士": 10, "土": 10, "吉": 10, "於": 10, "叶": 10, "葉": 10, "禁": 10,
        "新": 10, "無": 10, "鐵": 10, "計": 10, "尺": 8, "式": 8, "代": 8,
        "北": 8, "心": 7, "其": 7, "玉": 5, "允": 9, "丸": 9, "凡": 9,
        "川": 3, "州": 3, "琳": 3, "然": 4, "大": (6, 8)}


def parse_hui(t):
    m = RE_HUI.search(t)
    if not m:
        return None
    s = m.group(1)
    # 逐位候选
    outs = set()
    def rec(i, chars):
        if i == len(s):
            try:
                outs.add(_p(chars))
            except Exception:
                pass
            return
        ch = s[i]
        if ch in "十百":
            rec(i + 1, chars + [ch])
        elif ch in CN and ch not in "零〇":
            rec(i + 1, chars + [ch])
        elif ch in CONF:
            v = CONF[ch]
            for d in (v if isinstance(v, tuple) else (v,)):
                rec(i + 1, chars + [CN[d]])
            rec(i + 1, chars)
        elif ch.isdigit():
            rec(i + 1, chars + [CN[int(ch)]])
            rec(i + 1, chars)
        else:
            rec(i + 1, chars)
    rec(0, [])
    return sorted(v for v in outs if 0 < v < 40)


def _p(chars):
    tot = sec = num = 0
    for ch in chars:
        if ch in "零〇":
            continue
        if ch == "十":
            sec += (num or 1) * 10
            num = 0
        elif ch == "百":
            sec += (num or 1) * 100
            num = 0
        else:
            num = CN.index(ch)
    return tot + sec + num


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
            t = c["t"]
            if not t:
                continue
            v = parse_hui(t)
            if v is None and not RE_SHU.search(t):
                continue
            rows.append({"page": p, "col": i, "x0": c["x0"], "x1": c["x1"],
                         "y0": c["y0"], "text": t, "hui": v})
    return rows


if __name__ == "__main__":
    a = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    b = int(sys.argv[2]) if len(sys.argv) > 2 else 1320
    rows = scan(a, b)
    print("版心观测 %d 条" % len(rows))
    for r in rows:
        print("p%-5d c%-3d x[%6.0f,%6.0f] y%5.0f 回=%-10s %r"
              % (r["page"], r["col"], r["x0"], r["x1"], r["y0"],
                 ",".join(map(str, r["hui"])) if r["hui"] else "-", r["text"]))
