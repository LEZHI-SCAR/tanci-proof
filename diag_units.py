# -*- coding: utf-8 -*-
"""检查页内单元序列，定位版心行实际位置。"""
import json, re, os, sys

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
RE_HUI = re.compile(r"第([0-9一二三四五六七八九十百零两]+)回")
RE_SHU = re.compile(r"(筆生花|生花|繡像|綉像)")
RE_JUAN = re.compile(r"^[捲卷]?([0-9一二三四五六七八九十]+)[捲卷]?$")


def main():
    pages = json.load(open(os.path.join(BASE, "work", "book_base.json"),
                           encoding="utf-8"))["pages"]
    want = [int(x) for x in (sys.argv[1:] or ["58", "96", "12", "517"])]
    for pg in pages:
        if pg["p"] not in want:
            continue
        u = pg["u"]
        n = len(u)
        print("=" * 78)
        print("p%d  单元数 %d  kind=%s" % (pg["p"], n, pg.get("kind")))
        # 头部 8
        for i in range(min(8, n)):
            print("   H%-3d %r" % (i, u[i][:40]))
        # 尾部 12
        for i in range(max(0, n - 12), n):
            print("   T%-3d %r" % (i, u[i][:40]))
        # 版心候选
        print("   --- 版心候选 ---")
        for i, t in enumerate(u):
            s = t.strip()
            if RE_SHU.search(s) or RE_JUAN.match(s) or (RE_HUI.match(s) and len(s) <= 12):
                print("   X%-3d %r" % (i, s[:40]))


if __name__ == "__main__":
    main()
