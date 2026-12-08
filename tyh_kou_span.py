# -*- coding: utf-8 -*-
"""《天雨花》排印本：书口回号 -> 每回页范围（主索引构建）

原理：书口在页的极左/极右交替标注「当前回次」，
      故某回所占页 = 相邻书口回号跳变点之间的页区间。
      这比回目标题 OCR 更抗漏识。
"""
import os, re, json, glob, collections

WORK = r"D:\Program Files\WorkBuddy\bshtmp\books\tianyuhua_pai"
OCR = os.path.join(WORK, "ocr")
CN = "0-9一二三四五六七八九十百零两"
RE_ONLY = re.compile(r"^第([%s]{1,4})回$" % CN)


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
page_kou = {}
for f in files:
    d = json.load(open(f, encoding="utf-8"))
    pg = d["page"]
    vals = []
    for it in d["items"]:
        t = it["text"].strip()
        m = RE_ONLY.match(t)
        if not m:
            continue
        n = cn2int(m.group(1))
        if not n or n > 60:
            continue
        side = "L" if it["x0"] < 400 else "R"
        vals.append((n, side, t))
    if vals:
        page_kou[pg] = vals

pgs = sorted(page_kou)
print("总页 %d，有书口回号的页 %d" % (len(files), len(pgs)))
print("前若干页(含目录)：")
for pg in pgs[:12]:
    print("  p%04d %s" % (pg, page_kou[pg]))

# 目录页判定：p1-p10 之前的多回号同页
print()
print("=== 逐页书口回号（跳变检测） ===")
prev = None
spans = collections.OrderedDict()
for pg in pgs:
    ns = sorted(set(n for n, _, _ in page_kou[pg]))
    cur = ns[0] if len(ns) == 1 else None
    if prev is not None and cur is not None and cur != prev:
        spans.setdefault(cur, []).append(pg)
        print("  p%04d: 第%d回 -> 第%d回" % (pg, prev, cur))
    prev = cur if cur is not None else prev

print()
print("=== 各回出现的页（按书口） ===")
by_num = collections.defaultdict(list)
for pg in pgs:
    for n, s, t in page_kou[pg]:
        by_num[n].append(pg)
for n in sorted(by_num):
    p = by_num[n]
    print("  第%-3d回  %3d页  p%04d..p%04d  %s" % (
        n, len(p), min(p), max(p),
        p if len(p) <= 12 else str(p[:6]) + "..." + str(p[-3:])))
