# -*- coding: utf-8 -*-
"""《天雨花》排印本：回目标题精确检测（两种版式）
  A 同行式：第X回 + 联句  (第一回武曲星樂善村除害)
  B 分行式：第X回 独占一行 + 下方 1~2 行短联句 (第四回 / 留春圜妒婦受辱 / 秋桂軒冤魂索命)
排除：书口纯回号（页极左/极右，且无联句伴随）
"""
import os, re, json, glob, collections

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

# 判定联句行：短（4~12字）、非回号、非纯数字/页码
def is_lianju(t):
    t = t.strip()
    if not t or RE_ONLY.match(t):
        return False
    if len(t) < 4 or len(t) > 14:
        return False
    if re.match(r"^[\d\s．.、]+$", t):
        return False
    return True


titles = []       # (page, num, mode, text)
kou_seq = {}      # page -> list of (num, side, text)

for pg in sorted(pages):
    items = pages[pg]
    kou_seq[pg] = []
    for i, it in enumerate(items):
        t = it["text"].strip()
        m = RE_ONLY.match(t)
        if m:
            n = cn2int(m.group(1))
            if not n or n > 60:
                continue
            side = "L" if it["x0"] < 400 else "R"
            kou_seq[pg].append((n, side, t))
            # --- B 分行式：向后同栏找联句 ---
            lian = []
            for j in range(i + 1, min(i + 8, len(items))):
                it2 = items[j]
                if it2["x0"] < 400 != (it["x0"] < 400):
                    break            # 跨栏，跳过
                if it2["y0"] - it["y0"] > 320:
                    break
                t2 = it2["text"].strip()
                if is_lianju(t2):
                    lian.append(t2)
                elif len(t2) > 20:
                    break            # 进入正文
            if lian:
                titles.append((pg, n, "B", t + "|" + "|".join(lian)))
            continue
        m = RE_HEAD.match(t)
        if m:
            n = cn2int(m.group(1))
            if not n or n > 60:
                continue
            titles.append((pg, n, "A", t))

print("=== 回目标题 %d 条 ===" % len(titles))
by_num = collections.defaultdict(list)
for t in titles:
    by_num[t[1]].append(t)
for n in sorted(by_num):
    for t in by_num[n]:
        print("  第%-3d回 p%04d [%s] %s" % (n, t[0], t[2], t[3]))

seq = sorted(by_num)
print()
print("回目序列:", seq)
print("缺标题的回:", [n for n in range(min(seq), max(seq) + 1) if n not in by_num])

print()
print("=== 书口回号序列（每页） ===")
for pg in sorted(kou_seq):
    if kou_seq[pg]:
        print("  p%04d %s" % (pg, [(n, s) for n, s, _ in kou_seq[pg]]))

json.dump({"titles": titles,
           "kou": {str(k): v for k, v in kou_seq.items()}},
          open(os.path.join(WORK, "work", "hui_index.json"), "w",
               encoding="utf-8"), ensure_ascii=False)
print("\n-> %s" % os.path.join(WORK, "work", "hui_index.json"))
