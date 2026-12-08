# -*- coding: utf-8 -*-
"""探查《天雨花》排印本回号行的位置特征，区分「书口回号」与「真回目标题」。"""
import os, re, json, glob, collections

WORK = r"D:\Program Files\WorkBuddy\bshtmp\books\tianyuhua_pai"
OCR = os.path.join(WORK, "ocr")

RE_HUI_ONLY = re.compile(r"^第([0-9一二三四五六七八九十百零两]{1,4})回$")
RE_HUI_FULL = re.compile(r"^第([0-9一二三四五六七八九十百零两]{1,4})回[\s·、．.\-—]*(\S.*)$")

files = sorted(glob.glob(os.path.join(OCR, "p*.json")))
only_pos = collections.Counter()   # 纯回号 -> x 分布
full_hits = []                     # 回号+联句

for f in files:
    d = json.load(open(f, encoding="utf-8"))
    for it in d["items"]:
        t = it["text"].strip()
        if RE_HUI_ONLY.match(t):
            only_pos[it["x0"]] += 1
        m = RE_HUI_FULL.match(t)
        if m and m.group(2):
            full_hits.append((d["page"], it["x0"], it["y0"], t))

print("=== 纯回号 x0 分布 (top 20) ===")
for x, c in only_pos.most_common(20):
    print("  x0=%-5d  %d" % (x, c))
print("纯回号总数:", sum(only_pos.values()))

print()
print("=== 回号+联句 命中 %d 条 ===" % len(full_hits))
for h in full_hits[:60]:
    print("  p%04d x=%-5d y=%-5d %s" % h)

# 纯回号按页分组，看序列
print()
print("=== 前 80 页的纯回号序列 (按 x 分左右书口) ===")
seq = collections.defaultdict(list)
for f in files:
    d = json.load(open(f, encoding="utf-8"))
    pg = d["page"]
    ls, rs = [], []
    for it in d["items"]:
        t = it["text"].strip()
        if RE_HUI_ONLY.match(t):
            (ls if it["x0"] < 400 else rs).append((it["x0"], t))
    if ls or rs:
        seq[pg] = (ls, rs)
for pg in sorted(seq)[:80]:
    ls, rs = seq[pg]
    print("  p%04d  L=%s  R=%s" % (pg, [t for _, t in ls], [t for _, t in rs]))
