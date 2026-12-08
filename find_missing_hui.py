# -*- coding: utf-8 -*-
"""定位缺失的回目标题（第4/6/25回）：用书口回号确定起始页，再列出该页所有行。"""
import os, re, json, glob, collections

WORK = r"D:\Program Files\WorkBuddy\bshtmp\books\tianyuhua_pai"
OCR = os.path.join(WORK, "ocr")
CN = "0-9一二三四五六七八九十百零两"
RE_HUI_ONLY = re.compile(r"^第([%s]{1,4})回$" % CN)


def cn2int(s):
    if s.isdigit():
        return int(s)
    d = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6,
         "七": 7, "八": 8, "九": 9}
    u = {"十": 10, "百": 100, "千": 1000}
    tot, num = 0, 0
    for ch in s:
        if ch in d:
            num = d[ch]
        elif ch in u:
            tot += (num or 1) * u[ch]
            num = 0
    return tot + num


files = sorted(glob.glob(os.path.join(OCR, "p*.json")))
pages = {}
for f in files:
    d = json.load(open(f, encoding="utf-8"))
    pages[d["page"]] = d["items"]

# 书口回号 -> 首次出现页
first_kou = {}
for pg in sorted(pages):
    for it in pages[pg]:
        t = it["text"].strip()
        m = RE_HUI_ONLY.match(t)
        if m:
            n = cn2int(m.group(1))
            if n and 1 <= n <= 60:
                first_kou.setdefault(n, []).append(pg)
print("=== 各回号书口首次出现页 ===")
for n in sorted(first_kou):
    print("  第%-3d 回  书口首现 p%s  (共%d页)" % (n, first_kou[n][0], len(first_kou[n])))

targets = [4, 6, 25]
for n in targets:
    pgs = first_kou.get(n, [])
    if not pgs:
        print("\n### 第%d回：书口未出现" % n)
        continue
    p0 = pgs[0]
    print("\n" + "=" * 70)
    print("### 第%d回  书口首现 p%04d  —— 列出 p%04d ~ p%04d 全部行"
          % (n, p0, p0 - 2, p0 + 1))
    for pg in range(p0 - 2, p0 + 2):
        if pg not in pages:
            continue
        print("--- p%04d ---" % pg)
        for it in pages[pg]:
            t = it["text"].strip()
            if t:
                print("   x=%-5d y=%-5d  %s" % (it["x0"], it["y0"], t))
