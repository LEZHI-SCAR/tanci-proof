# -*- coding: utf-8 -*-
"""针对回28 / 回30 / 回24，按《全文整理》目录区记载的首联在正文中检索。

注意：目录区记载与正文回目栏的首联**不同源**（目录是后刻/另排），
因此要用「首联子串」而非整串比对，且必须排除目录页 p10/p11。
"""
import sys, os, difflib
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from search_couplet import index, sim

IDX = index()

# 回 -> 若干首联候选（简繁都试）
T = {
    28: ["乞恩封藩兒愛烴行毒計害主栽", "乞恩封薄兒愛婢", "乞恩封薄儿爱婢",
         "乞恩街薄兒愛蛭行毒計害主栽"],
    30: ["二獅明陰消風孽荷號恩職主華村", "亡獅吼消夙孽荷恩職主材",
         "消風孽荷號恩職", "明陰消風孽"],
    24: ["弱質代呈黃賢妻因言", "弱質代呈黄贤妻因言", "弱質代呈", "黃賢妻"],
}


def probe(v, tgts):
    print("=" * 96)
    print("=== 回%d" % v)
    rows = IDX["all"]
    for t in tgts:
        tgt = t
        scored = []
        for p, txt, x0, x1 in rows:
            if p in (10, 11):
                continue
            n = len(tgt)
            best = 0.0
            for seg in (txt[:n], txt[-n:] if len(txt) > n else txt):
                s = sim(tgt, seg)
                best = max(best, s)
            # 子串包含度
            if tgt in txt:
                best = max(best, 0.95)
            if best >= 0.55:
                scored.append((best, p, txt, x0))
        scored.sort(key=lambda r: -r[0])
        print("  目标 %r" % t)
        for s, p, txt, x0 in scored[:5]:
            print("     sim=%.3f p%-5d x0=%-6.0f %r" % (s, p, x0, txt[:46]))
        if not scored:
            print("     (无 >=0.55 命中)")


if __name__ == "__main__":
    for v in sorted(T):
        probe(v, T[v])
