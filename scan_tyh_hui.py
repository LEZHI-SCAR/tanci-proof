# -*- coding: utf-8 -*-
"""《天雨花》排印本：全书回号普查
- 真回目：形如「第X回 + 联句」（同行），也可能联句另起一行
- 书口回号：纯回号，位于页极左/极右
输出：回号-页码对照表 + 缺失回目定位
"""
import os, re, json, glob, collections

WORK = r"D:\Program Files\WorkBuddy\bshtmp\books\tianyuhua_pai"
OCR = os.path.join(WORK, "ocr")

CN = "0-9一二三四五六七八九十百零两"
RE_HUI_ONLY = re.compile(r"^第([%s]{1,4})回$" % CN)
RE_HUI_HEAD = re.compile(r"^第([%s]{1,4})回[\s·、．.,\-—]*(\S.*)$" % CN)


def cn2int(s):
    """中文数字转 int（覆盖到千）。"""
    s = s.strip()
    if s.isdigit():
        return int(s)
    digits = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
              "六": 6, "七": 7, "八": 8, "九": 9}
    units = {"十": 10, "百": 100, "千": 1000}
    total, num = 0, 0
    for ch in s:
        if ch in digits:
            num = digits[ch]
        elif ch in units:
            u = units[ch]
            if num == 0:
                num = 1
            total += num * u
            num = 0
    return total + num


files = sorted(glob.glob(os.path.join(OCR, "p*.json")))
book = []          # (page, x0, y0, num, kind, text)
for f in files:
    d = json.load(open(f, encoding="utf-8"))
    for it in d["items"]:
        t = it["text"].strip()
        m = RE_HUI_ONLY.match(t)
        if m:
            n = cn2int(m.group(1))
            if n is None or n <= 0 or n > 120:
                continue
            pos = "L" if it["x0"] < 400 else "R"
            book.append((d["page"], it["x0"], it["y0"], n, "kou", pos, t))
            continue
        m = RE_HUI_HEAD.match(t)
        if m:
            n = cn2int(m.group(1))
            if n is None or n <= 0 or n > 120:
                continue
            book.append((d["page"], it["x0"], it["y0"], n, "title", "M", t))

by_num = collections.defaultdict(list)
for b in book:
    by_num[b[3]].append(b)

print("=== 各回号出现情况 ===")
print("回  回目标题页  书口页数  书口页码范围")
titles = {}
for n in sorted(by_num):
    ts = [b for b in by_num[n] if b[4] == "title"]
    ks = [b for b in by_num[n] if b[4] == "kou"]
    if ts:
        titles[n] = ts[0]
        pgs = "%d-%d" % (min(b[0] for b in ts), max(b[0] for b in ts))
        print("%3d  p%-6s %4d      %s" % (n, pgs, len(ks), pgs))
    else:
        print("%3d  -------- %4d      (无回目标题)" % (n, len(ks)))

print()
print("=== 有回目标题的回（按页序） ===")
for n in sorted(titles):
    b = titles[n]
    print("  第%-4s 回  p%04d x=%d y=%d  %s" % (n, b[0], b[1], b[2], b[6]))

print()
print("=== 回目序列（仅标题） ===")
seq = [n for n in sorted(titles)]
print(seq)
print("连续性检查:")
missing = [n for n in range(min(seq), max(seq) + 1) if n not in titles]
print("  缺回目标题的回:", missing)

print()
print("=== 书口回号逐页序列（前 120 页） ===")
kou = [b for b in book if b[4] == "kou"]
kou.sort(key=lambda b: (b[0], b[1]))
by_page = collections.defaultdict(list)
for b in kou:
    by_page[b[0]].append(b)
for pg in sorted(by_page)[:120]:
    print("  p%04d  %s" % (pg, [(b[5], b[6], b[3]) for b in by_page[pg]]))
