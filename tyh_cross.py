# -*- coding: utf-8 -*-
"""正文回目 <-> 目录回目表 交叉验证

用目录的权威回目联句（含 OCR 噪声）去校正正文的回目标题，
反之亦然。两边都有时给出置信度。

输出：
    work/hui_cross.json  {回号: {"title":..., "lian":[...], "src":...}}
"""
import os
import config_paths as _cfg
import os, re, json, glob, collections, difflib

WORK = os.path.join(_cfg.BASE, r"books\tianyuhua_pai")
OCR = os.path.join(WORK, "ocr")
TOC = os.path.join(WORK, "work", "toc_table.json")
OUT = os.path.join(WORK, "work", "hui_cross.json")

CN = "0-9一二三四五六七八九十百零两"
RE_TITLE = re.compile(r"^第([%s]{1,4})回[\s·、．.,\-—]*(.*)$" % CN)
RE_ONLY = re.compile(r"^第([%s]{1,4})回$" % CN)

Y_TITLE = (100, 300)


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


def norm(s):
    return re.sub(r"[^\w一-鿿]", "", s or "")


def sim(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()


toc = json.load(open(TOC, encoding="utf-8"))
toc = {int(k): v for k, v in toc.items()}
toc_lian = {n: [norm(x) for x in v["lian"]] for n, v in toc.items()}

# 正文回目候选
body = collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(OCR, "p*.json"))):
    d = json.load(open(f, encoding="utf-8"))
    for it in d["items"]:
        t = it["text"].strip()
        if not (Y_TITLE[0] <= it["y0"] <= Y_TITLE[1]):
            continue
        m = RE_TITLE.match(t)
        if not m:
            continue
        n = cn2int(m.group(1))
        if not n or n > 60:
            continue
        rest = m.group(2).strip()
        body[n].append({"page": d["page"], "text": t, "lian": rest,
                        "x": it["x0"], "y": it["y0"]})

print("=== 正文/目录 交叉验证 ===")
print("回  正文页  正文回目                              目录联句                       相似度")
cross = {}
for n in sorted(body):
    best = None
    for b in body[n]:
        cand = norm(b["lian"]) if b["lian"] else ""
        for tl in toc_lian.get(n, []):
            s = sim(cand, tl) if cand else 0.0
            if best is None or s > best[0]:
                best = (s, b, tl)
    tl = " | ".join(toc[n]["lian"]) if n in toc else ""
    if best:
        print("%3d  p%-5d %-36s %-28s %.2f"
              % (n, best[1]["page"], best[1]["text"][:34], tl[:26], best[0]))
        cross[n] = {"title": best[1]["text"], "page": best[1]["page"],
                    "lian_body": best[1]["lian"],
                    "lian_toc": toc[n]["lian"] if n in toc else [],
                    "sim": round(best[0], 3)}
    else:
        print("%3d  (正文无)" % n)

# 只在目录出现（正文尚未 OCR 到 或 回目未检出）
only_toc = [n for n in toc if n not in body]
print("\n只在目录出现:", only_toc)
only_body = [n for n in body if n not in toc]
print("只在正文出现:", only_body)

json.dump({str(k): v for k, v in cross.items()},
          open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
print("-> %s" % OUT)
