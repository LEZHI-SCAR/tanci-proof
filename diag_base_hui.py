# -*- coding: utf-8 -*-
"""诊断底稿(book_base.json)中的回目行分布，定位重复/缺号来源。"""
import json, re, os, collections, sys

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
RE = re.compile(r"^第([0-9一二三四五六七八九十百零两]+)回")


def cn2int(s):
    d = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6,
         "七": 7, "八": 8, "九": 9}
    if s.isdigit():
        return int(s)
    total = 0
    if s.startswith("十"):
        total = 10
        s = s[1:]
        if s:
            return total + d.get(s, 0)
        return total
    if "十" in s:
        parts = s.split("十")
        i = parts[0]
        j = parts[1] if len(parts) > 1 else ""
        total = (d.get(i, 1) if i else 1) * 10
        if j:
            total += d.get(j[0], 0)
        return total
    v = 0
    for ch in s:
        v = v * 10 + d.get(ch, 0)
    return v


def main():
    p = os.path.join(BASE, "work", "book_base.json")
    d = json.load(open(p, encoding="utf-8"))
    pages = d["pages"]
    hits = []
    for pg in pages:
        for ui, t in enumerate(pg["u"]):
            s = t.strip()
            m = RE.match(s)
            if m:
                hits.append((pg["p"], ui, s, cn2int(m.group(1))))
    print("底稿页数: %d   回目行: %d" % (len(pages), len(hits)))
    bypage = collections.defaultdict(list)
    for pno, ui, s, v in hits:
        bypage[pno].append((ui, s, v))
    print("含回目的页数: %d" % len(bypage))
    print()
    print("=== 各页回目（按页序） ===")
    seen = collections.Counter()
    for pno in sorted(bypage):
        for ui, s, v in bypage[pno]:
            seen[v] += 1
        vals = ", ".join("%s(p%d,u%d)" % (s, pno, ui) for ui, s, v in bypage[pno])
        print("  p%-5d %s" % (pno, vals))
    print()
    print("=== 重复的回号 ===")
    for v, c in sorted(seen.items()):
        if c > 1:
            print("  第%d回 出现 %d 次" % (v, c))
    nums = sorted(seen)
    print()
    print("回号范围 %d~%d" % (nums[0], nums[-1]))
    missing = [x for x in range(nums[0], nums[-1] + 1) if x not in seen]
    print("缺失: %s" % missing)


if __name__ == "__main__":
    main()
