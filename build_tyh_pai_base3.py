# -*- coding: utf-8 -*-
"""**《天雨花》民国排印本底稿 v4（识典正文 × RapidOCR 回目骨架，双源合并）**。

为什么要合并
------------
两个 OCR 源各有长短板，**互补而非替代**：

| 源 | 长处 | 短处 |
|---|---|---|
| **识典古籍 OCR**（ALTO 结构化） | 段落级结构、**文字多 19.6%**、保留夹注、**书口污染仅 5 处** | **缺 3 个回目标题**（17/31/39，落在插图页） |
| **自建 RapidOCR**（+ 坐标） | **60 回回目骨架齐全**（回目题 + 联句 + 页区间） | 漏识 18.4%、书口每页 1–2 行、**丢夹注** |

⇒ v4 = **识典提供正文单元（+19.6% 字、段落粒度）**
　　　+ **RapidOCR 提供 60 回骨架（回号／回目题／联句／页区间）**
　　　+ **页号口径统一**（两者页号同口径，已实测：识典块 prefix p 的 A/B 块
　　　　 ＝ PDF 页 2p+1 / 2p+2；实测 11 个采样点的字符覆盖度 0.69~0.83 且唯一）

页号口径（★ 与 v2 的 `page_start/page_end` 同为**全书连续 PDF 页号**）
--------------------------------------------------------------
  卷1 = 1..241｜卷2 = 242..472｜卷3 = 473..739｜卷4 = 740..978
  识典侧：卷内 pdfp = 2×块前缀 + (1 if A else 2)；卷内 pdfp 的全局页 = 卷偏移 + pdfp

输出
----
  work/tyh_pai_base_v4.json   底稿 v4（60 回分段，单元来自识典）
  logs/tyh_pai_base_v4_report.json  统计 + 与 v2/v3 的对照

用法（环境 A）：
  D:/Python/Python314/python.exe build_tyh_pai_base3.py
"""
import argparse
import collections
import glob
import json
import os
import re
import sys

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
SRC = r"D:/文稿夹/新书/天雨花-陶贞怀/民国二十三年(1934)标点排印本"
WORK = os.path.join(BASE, "work")
V2_BASE = os.path.join(BASE, "books", "tianyuhua_pai", "work", "book_base.json")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
CN_NUM = "一二三四五六七八九十百零〇两"
BLOCK_HDR = re.compile(r"^\[(\d+)_(\d+)\s+(\d+)(\w)\]\s*$")
KOU = re.compile(r"天雨花第[%s]+回" % CN_NUM)
PAGE_NUM = re.compile(r"^[%s0-9]{1,3}$" % CN_NUM)
HUI_TITLE = re.compile(r"^第([%s]+)回" % CN_NUM)
RE_JUAN_TITLE = re.compile(r"^[%s雨花華]+卷[%s]$" % (CN_NUM, CN_NUM))
# 各卷的 PDF 页数（实测：与自建 RapidOCR 的页数一致）
VOL_PAGES = {1: 241, 2: 231, 3: 267, 4: 239}
VOL_OFFSET = {}
_acc = 0
for _v in sorted(VOL_PAGES):
    VOL_OFFSET[_v] = _acc
    _acc += VOL_PAGES[_v]


def cn2int(s):
    if s.isdigit():
        return int(s)
    d = {"零": 0, "〇": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
         "六": 6, "七": 7, "八": 8, "九": 9}
    u = {"十": 10, "百": 100}
    tot, num = 0, 0
    for ch in s:
        if ch in d:
            num = d[ch]
        elif ch in u:
            tot += (num or 1) * u[ch]
            num = 0
    return tot + num


def clean(t):
    t = re.sub(r"<figure>.*?</figure>", "", t, flags=re.S)
    t = re.sub(r"<[^>]+>", "", t)
    t = KOU.sub("", t)
    return t.strip()


def parse(path):
    """→ [(卷内 PDF 页号, 原文)]"""
    out = []
    cur = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            m = BLOCK_HDR.match(line.strip())
            if m:
                cur = 2 * int(m.group(3)) + (1 if m.group(4) == "A" else 2)
                continue
            if line.startswith("<p>") and cur is not None:
                out.append((cur, line[3:]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--v2", default=V2_BASE)
    ap.add_argument("--out-base", default=os.path.join(WORK, "tyh_pai_base_v4.json"))
    ap.add_argument("--report", default=os.path.join(BASE, "logs", "tyh_pai_base_v4_report.json"))
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.src, "*识典古籍OCR_天雨花*.txt")))
    if not files:
        print("★ 没有找到识典 OCR 文件：%s" % a.src)
        return 2

    # ---------- 1. 识典 → 页/单元 ----------
    pages = []
    stat = collections.Counter()
    for fp in files:
        vol = int(re.match(r"(\d+)", os.path.basename(fp)).group(1))
        for pdfp, t in parse(fp):
            if "<figure>" in t and not t.replace("<figure>", "").strip():
                stat["figure"] += 1
                continue
            t2 = clean(t)
            if not t2:
                continue
            if PAGE_NUM.match(t2):
                stat["pageno"] += 1
                continue
            if KOU.search(t):
                stat["kou_removed"] += 1
            if RE_JUAN_TITLE.match(t2):
                stat["juan_title"] += 1
            g = VOL_OFFSET[vol] + pdfp
            if pages and pages[-1]["g"] == g and pages[-1]["vol"] == vol:
                pages[-1]["units"].append(t2)
            else:
                pages.append({"vol": vol, "pdfp": pdfp, "g": g, "units": [t2]})
    print("识典侧：%d 页（含字）/ %d 单元 / %d 汉字"
          % (len(pages), sum(len(p["units"]) for p in pages),
             sum(len(HAN.findall(u)) for p in pages for u in p["units"])))

    # 页号 → 单元全局序号
    g2idx = {p["g"]: i for i, p in enumerate(pages)}

    # ---------- 2. v2 回目骨架 ----------
    v2 = json.load(open(a.v2, encoding="utf-8"))
    chapters = []
    for c in sorted(v2["chapters"], key=lambda x: x["n"]):
        g0, g1 = c.get("page_start"), c.get("page_end")
        if not g0:
            chapters.append({"n": c["n"], "title": c.get("title"), "lian": c.get("lian"),
                             "g0": None, "g1": None, "units": [], "src": "v2_no_page"})
            continue
        chapters.append({"n": c["n"], "title": c.get("title"), "lian": c.get("lian"),
                         "g0": g0, "g1": g1, "units": [], "src": "v2"})

    # ---------- 3. 分配单元到回目 ----------
    #  单元归属：按「全局页」落在 [g0, g1] 区间
    for ch in chapters:
        if ch["g0"] is None:
            continue
        for i, p in enumerate(pages):
            if ch["g0"] <= p["g"] <= ch["g1"]:
                ch["units"].extend(p["units"])
    #  边界校正：回目标题段（识典独立成段的）从正文里摘出来，作为 title
    n_title_from_sd = 0
    for ch in chapters:
        for u in ch["units"]:
            m = HUI_TITLE.match(u)
            if m and cn2int(m.group(1)) == ch["n"] and len(u) <= 40:
                ch["title_sd"] = u
                ch["units"].remove(u)
                n_title_from_sd += 1
                break

    # ---------- 4. 覆盖核查 ----------
    n_units_total = sum(len(c["units"]) for c in chapters)
    n_han_total = sum(len(HAN.findall(u)) for c in chapters for u in c["units"])
    n_units_all = sum(len(p["units"]) for p in pages)
    n_han_all = sum(len(HAN.findall(u)) for p in pages for u in p["units"])
    empty = [c["n"] for c in chapters if not c["units"]]

    # ---------- 5. 与 v2 对照 ----------
    v2_han = 0
    for c in v2["chapters"]:
        for ln in c.get("paras", []):
            for u in ln:
                v2_han += len(HAN.findall(u))
    print("\n与 v2 底稿（RapidOCR 源）对照：")
    print("  回目 %d → %d（其中回目题取自识典 %d 条，其余 %d 条取自 v2）"
          % (len(v2["chapters"]), len(chapters), n_title_from_sd,
             len(chapters) - n_title_from_sd))
    print("  汉字 %d → %d（%+.1f%%）" % (v2_han, n_han_total,
                                        100.0 * (n_han_total - v2_han) / max(1, v2_han)))
    print("  未归属单元：%d（%d 字）" % (n_units_all - n_units_total,
                                        n_han_all - n_han_total))
    if empty:
        print("  ★ 无单元的回目：%s" % empty)

    json.dump({"chapters": chapters}, open(a.out_base, "w", encoding="utf-8"),
              ensure_ascii=False)
    rep = {"n_pages": len(pages), "n_units": n_units_total, "n_han": n_han_total,
           "n_hui": len(chapters), "title_from_shidian": n_title_from_sd,
           "unassigned_units": n_units_all - n_units_total,
           "unassigned_han": n_han_all - n_han_total,
           "v2_han": v2_han, "gain_pct": 100.0 * (n_han_total - v2_han) / max(1, v2_han),
           "empty_chapters": empty, "stat": dict(stat),
           "vol_pages": VOL_PAGES, "vol_offset": VOL_OFFSET}
    json.dump(rep, open(a.report, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n  -> %s" % a.out_base)
    print("  -> %s" % a.report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
