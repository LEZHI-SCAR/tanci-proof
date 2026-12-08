# -*- coding: utf-8 -*-
"""dump 指定页的：底稿单元 + 阅读序栏（含几何），并标出版心候选。"""
import os, sys, json, re
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from search_couplet import index

IDX = index()
BK = json.load(open(os.path.join(BASE, "work", "book_base.json"), encoding="utf-8"))
BP = {int(p["p"]): p for p in BK["pages"]}

RE_SHU = re.compile(r"[生華华筆笔花像繡绣捲卷圖图]")


def banxin_like(c):
    w = c["x1"] - c["x0"]
    t = c["t"]
    if w > 460:
        return False
    if RE_SHU.search(t) or re.search(r"第.{1,5}回", t):
        return True
    return False


def dump(p, ui_lo=0, ui_hi=None):
    print("=" * 110)
    pg = BP[p]
    us = pg["u"]
    print("### p%d  kind=%s  底稿单元 %d 个" % (p, pg["kind"], len(us)))
    hi = ui_hi if ui_hi is not None else len(us)
    for i in range(ui_lo, min(hi, len(us))):
        print("   ui%-4d %r" % (i, us[i]))
    cols = IDX["pages"].get(str(p), [])
    print("--- 阅读序栏 %d 个（标 * 为版心候选）" % len(cols))
    for i, c in enumerate(cols):
        w = c["x1"] - c["x0"]
        star = "*" if banxin_like(c) else " "
        print("   c%-4d w%-6.0f x[%6.0f,%6.0f] %s %r"
              % (i, w, c["x0"], c["x1"], star, c["t"][:56]))


if __name__ == "__main__":
    for a in sys.argv[1:]:
        p = int(a)
        dump(p)
