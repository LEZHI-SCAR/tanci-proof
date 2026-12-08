# -*- coding: utf-8 -*-
"""核对：回目标题页 vs 书口回号跳变点，定位版心标注规则。"""
import os, re, json, glob

WORK = r"D:\Program Files\WorkBuddy\bshtmp\books\tianyuhua_pai"
OCR = os.path.join(WORK, "ocr")
CN = "0-9一二三四五六七八九十百零两"
RE_ONLY = re.compile(r"^第([%s]{1,4})回$" % CN)
RE_HEAD = re.compile(r"^第([%s]{1,4})回[\s·、．.,\-—]*(\S.*)$" % CN)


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
    pages[d["page"]] = sorted(d["items"], key=lambda it: (it["y0"], it["x0"]))

target = [8, 25, 32, 42, 52, 73, 89, 96, 110, 124, 145, 155, 166, 176,
          183, 195, 203, 209, 224, 226, 245, 258, 271, 273, 274, 286, 304,
          317, 331, 344, 348, 358, 374, 390, 393, 402, 404, 418]
for pg in target:
    if pg not in pages:
        continue
    print("--- p%04d ---" % pg)
    for it in pages[pg]:
        t = it["text"].strip()
        if not t:
            continue
        tag = ""
        if RE_ONLY.match(t):
            tag = "  <<< 纯回号"
        elif RE_HEAD.match(t):
            tag = "  <<< 回号+联句"
        if len(t) <= 14 or tag:
            print("   x=%-5d y=%-5d %s%s" % (it["x0"], it["y0"], t, tag))
