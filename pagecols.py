# -*- coding: utf-8 -*-
"""阅读序几何分析：把 OCR item 重排为竖栏，建立「栏 -> 回号栏」真值。

为什么必须重排
--------------
`make_final.order_columns` 的规则：
    ry 小 = 原页更靠右 = 先读（竖排右起）
    栏内按 rx0 升序（上块先、下块后）
所以 **OCR JSON 里 items 的数组下标与阅读序无关**。
此前用下标当栏号做「下一栏」判断是错的 —— 本模块统一改用阅读序栏号。

对外接口
--------
class Page:
    cols: [(item, text, rx0, rx1, ry0, ry1)]  按阅读序
    def col_text(i)
    def find(sub) -> [i, ...]
"""
import os, re, json

BASE = os.path.dirname(os.path.abspath(__file__))
OCR = os.path.join(BASE, "ocr_cht")

_cache = {}


def load_page(page):
    if page in _cache:
        return _cache[page]
    f = os.path.join(OCR, "p%04d.json" % page)
    if not os.path.exists(f):
        _cache[page] = None
        return None
    d = json.load(open(f, encoding="utf-8"))
    items = d.get("items", [])
    if not items:
        _cache[page] = None
        return None
    it = sorted(items, key=lambda i: (i["ry0"] + i["ry1"]) / 2)
    cols, cur = [], [it[0]]
    for x in it[1:]:
        c = (x["ry0"] + x["ry1"]) / 2
        p = (cur[-1]["ry0"] + cur[-1]["ry1"]) / 2
        if abs(c - p) <= 0.6 * max(x["ry1"] - x["ry0"], 1) + 4:
            cur.append(x)
        else:
            cols.append(cur); cur = [x]
    cols.append(cur)
    out = []
    for col in cols:
        out.extend(sorted(col, key=lambda i: i["rx0"]))
    _cache[page] = out
    return out


def page_col_texts(page):
    items = load_page(page)
    if items is None:
        return []
    return [(it.get("text") or "").strip() for it in items]


def page_dump(page, lo=0, hi=None, tag=""):
    items = load_page(page)
    if items is None:
        print("p%d 无数据" % page)
        return
    hi = len(items) if hi is None else hi
    print("--- p%d  阅读序 %d 栏 %s" % (page, len(items), tag))
    for i in range(lo, min(hi, len(items))):
        it = items[i]
        print("   c%-3d rx[%4.0f,%4.0f] ry[%4.0f,%4.0f]  %r"
              % (i, it["rx0"], it["rx1"], it["ry0"], it["ry1"],
                 (it.get("text") or "").strip()[:40]))


if __name__ == "__main__":
    import sys
    for a in sys.argv[1:]:
        p, _, rest = a.partition(":")
        lo, _, hi = rest.partition("-")
        page_dump(int(p), int(lo) if lo else 0, int(hi) if hi else None)
