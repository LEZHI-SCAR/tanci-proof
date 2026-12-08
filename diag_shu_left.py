# -*- coding: utf-8 -*-
"""诊断残余的书名款行与重复回目的来源。"""
import json, os, re, sys, collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
import hui_authority

RE_SHU = re.compile(r"(生花|繡像|綉像|筆生花)")
RE_HUI = re.compile(r"^第([0-9一二三四五六七八九十百零两]+)回")


def main():
    pages = json.load(open(os.path.join(BASE, "work", "book_base.json"),
                           encoding="utf-8"))["pages"]
    inp = [(pg["p"], [(t, "") for t in pg["u"]]) for pg in pages]
    out = hui_authority.process(inp, drop_shumei=True)

    # 1) 残留书名款行的位置分布
    posdist = collections.Counter()
    samples = []
    for pno, units in out:
        n = len(units)
        for i, (text, pu) in enumerate(units):
            s = text.strip()
            if RE_SHU.search(s) and len(s) <= 16:
                posdist[n - 1 - i] += 1
                if len(samples) < 25:
                    samples.append((pno, n, i, n - 1 - i, s))
    print("残留书名款行: %d" % sum(posdist.values()))
    print("距页尾距离分布:", dict(sorted(posdist.items())[:12]))
    print()
    for x in samples:
        print("   p%-5d n=%-4d ui=%-4d 距尾%-3d %r" % x)

    # 2) 重复回目的来源
    print()
    print("=== 重复回目明细 ===")
    hits = []
    for pno, units in out:
        for i, (text, pu) in enumerate(units):
            s = text.strip()
            m = RE_HUI.match(s)
            if m:
                hits.append((pno, i, len(units), s, hui_authority.cn_to_int(m.group(1))))
    byv = collections.defaultdict(list)
    for pno, i, n, s, v in hits:
        byv[v].append((pno, i, n, s))
    for v in sorted(byv):
        if len(byv[v]) > 1:
            print("  第%d回 x%d:" % (v, len(byv[v])))
            for pno, i, n, s in byv[v]:
                print("      p%-5d ui=%-4d n=%-4d 距尾%-4d %r"
                      % (pno, i, n, n - 1 - i, s[:24]))


if __name__ == "__main__":
    main()
