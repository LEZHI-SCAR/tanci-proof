# -*- coding: utf-8 -*-
"""一次性构建全库列索引缓存。

背景
----
此前每次做「全库联句检索」都要重读 1319 个 OCR JSON（12MB）并重排栏序，
单次超过 15 分钟被超时中断。本模块把结果固化成一个 JSON 缓存，
后续所有检索都在内存里做，秒级返回。

产物
----
work/col_index.json
  {"pages": {"12": [{"t": ..., "x0":.., "x1":.., "y0":.., "y1":..}, ...], ...},
   "all":  [[page, text, x0, x1], ...]}   # 全库展平，便于快速相似度检索
"""
import os, sys, json

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from pagecols import load_page

OUT = os.path.join(BASE, "work", "col_index.json")


def build():
    pages = {}
    allrows = []
    for p in range(1, 1320):
        items = load_page(p)
        if not items:
            continue
        cols = []
        for it in items:
            t = (it.get("text") or "").strip()
            c = {"t": t, "x0": it["rx0"], "x1": it["rx1"],
                 "y0": it["ry0"], "y1": it["ry1"]}
            cols.append(c)
            if t:
                allrows.append([p, t, it["rx0"], it["rx1"]])
        pages[str(p)] = cols
        load_page.__globals__["_cache"].clear()   # 控制内存
    obj = {"pages": pages, "all": allrows}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    print("列索引: %d 页, %d 个非空栏 -> %s" % (len(pages), len(allrows), OUT))
    return obj


if __name__ == "__main__":
    build()
