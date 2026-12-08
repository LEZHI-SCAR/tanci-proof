# -*- coding: utf-8 -*-
"""用列索引缓存 dump 指定页的阅读序栏（含几何），快。"""
import sys, os, json
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from search_couplet import index

IDX = index()


def dump(a, b, mark=None):
    for p in range(a, b + 1):
        cols = IDX["pages"].get(str(p))
        if not cols:
            continue
        print("--- p%d  %d 栏" % (p, len(cols)))
        for i, c in enumerate(cols):
            t = c["t"]
            w = c["x1"] - c["x0"]
            flag = "  <<<" if (mark and mark in t) else ""
            print("   c%-3d w%-5.0f x[%6.0f,%6.0f] y[%5.0f,%5.0f] %r%s"
                  % (i, w, c["x0"], c["x1"], c["y0"], c["y1"], t[:44], flag))


if __name__ == "__main__":
    args = sys.argv[1:]
    mark = None
    if args and args[0].startswith("--mark="):
        mark = args[0].split("=", 1)[1]
        args = args[1:]
    for a in args:
        if "-" in a:
            x, y = a.split("-")
            dump(int(x), int(y), mark)
        else:
            dump(int(a), int(a), mark)
