# -*- coding: utf-8 -*-
"""统计底稿 JSON（work/book_base.json）里的回目 unit。

OCR 会把「二十」识成「吉」、「三十」识成「卅/丗」、「十」识成「士/土」，
所以回号正则要放宽，且中文数字转换要能容忍错字。

产出 work/base_hui_units.json：{回次: [(页码, unit序号, 原文), ...]}
"""
import os, re, json

BASE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(BASE, "work", "book_base.json")
OUT = os.path.join(BASE, "work", "base_hui_units.json")

CN = "零一二三四五六七八九"
# 常见 OCR 错字 -> 正确数字字
FIX = {"吉": "十", "士": "十", "土": "十", "丗": "卅", "廿": "二十",
       "卅": "卅", "卌": "卌", "一": "一"}
RE = re.compile(r"^第([0-9一二三四五六七八九十百零兩两吉丗廿卅]{1,6})回")


def cv(s):
    s = "".join(FIX.get(c, c) for c in s)
    if s.isdigit():
        return int(s)
    if "卅" in s:
        a = s.replace("卅", "")
        return 30 + (cv(a) if a else 0)
    if len(s) == 1:
        return CN.index(s) if s in CN else 0
    if s.count("十") == 1:
        a, b = s.split("十", 1)
        av = CN.index(a) if a and a in CN else 1
        bv = CN.index(b) if b and b in CN else 0
        return av * 10 + bv
    return 0


def main():
    d = json.load(open(SRC, encoding="utf-8"))
    pages = d["pages"]
    found = {}
    loose = []
    for pg in pages:
        for i, u in enumerate(pg["u"]):
            s = u.strip()
            m = RE.match(s)
            if m:
                v = cv(m.group(1))
                if 1 <= v <= 32:
                    found.setdefault(v, []).append([pg["p"], i, s[:60]])
                continue
            # 黏连：行内任意位置出现回号
            for mm in RE.finditer(s):
                v = cv(mm.group(1))
                if 1 <= v <= 32:
                    loose.append([pg["p"], i, v, s[:70]])
                    break

    print("底稿回号 unit（独占开头）覆盖回次: %s" % sorted(found))
    print("缺: %s" % [v for v in range(1, 33) if v not in found])
    print()
    for v in sorted(found):
        print("  第%2d回:" % v, found[v][:2])
    print()
    print("黏连行内回号 %d 条，页码分布:" % len(loose))
    seen = set()
    for p, i, v, s in loose:
        if p in seen:
            continue
        seen.add(p)
    print("  涉及页:", sorted(seen)[:40])

    json.dump(dict(exact=found, loose=loose[:4000]),
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print()
    print("已写:", OUT)


if __name__ == "__main__":
    main()
