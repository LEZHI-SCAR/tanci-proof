# -*- coding: utf-8 -*-
"""**《天雨花》民国排印本底稿构建器 v3（识典古籍 OCR 源）**。

★ 为什么要有 v3：v2（`build_tyh_pai_base.py`）用的是**自建 RapidOCR** 源，
  实测该源有两处硬伤：
    ① **漏识 18.5% 的字**：RapidOCR 侧 529,741 字 vs 识典侧 627,903 字
       （分卷：+19.4% / +16.0% / +19.5% / +19.0%）
    ② **书口污染**：每页 1–2 行「天雨花 第X回」+ 页码行混入正文
       （v2 靠 y 坐标剔除；识典源的书口污染实测**全书仅 5 处**）
  且 RapidOCR **丢失夹注**（民国本的双行夹注在识典源里完整保留）。

v3 的输入是**识典古籍 OCR 的 ALTO 文本导出**（无坐标），因此：
  * 单元 = **段落**（而非行）——语义上比行更接近《榴花梦》底稿的「竖栏单元」；
  * 回目 = 以「第X回」开头的段落（独立成条目）；
  * 书口/页码 = 靠**文本形态**剔除（全书仅 5 处 + 纯数字段），**不依赖坐标**。

★ 页号口径（已实测确认）：
  识典块头 `[594715_00002 00000A]` = ALTO 文档 id + 块号（5 位数字 + 列标 A/B）。
  **PDF 是双页扫描** ⇒ 一个块前缀含两个书页：
      书页号 = 2 × 块前缀 + (1 if 列标=='A' else 2)
  实测：块 prefix10/A ↔ RapidOCR PDF 页 21 ✔（块前缀 10 → 书页 21/22）

输出：
  work/tyh_pai_base_sd.json      底稿 v3（识典源）
  work/tyh_pai_hui_sd.json       回目索引 v3
  logs/tyh_pai_base_sd_report.json  统计 + 与 v2 底稿的对照

用法（环境 A，纯读文件）：
  D:/Python/Python314/python.exe build_tyh_pai_base2.py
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
# 提要栏（民国本回目旁的「却非家事單表陽湖人」式注）
RE_TIYI = re.compile(r"^(却非|單表|单表|此非|非).{2,14}$")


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
    """→ [(书页号, 原文)]"""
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
    ap.add_argument("--out-base", default=os.path.join(WORK, "tyh_pai_base_sd.json"))
    ap.add_argument("--out-hui", default=os.path.join(WORK, "tyh_pai_hui_sd.json"))
    ap.add_argument("--report", default=os.path.join(BASE, "logs", "tyh_pai_base_sd_report.json"))
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.src, "*识典古籍OCR_天雨花*.txt")))
    if not files:
        print("★ 没有找到识典 OCR 文件：%s" % a.src)
        return 2
    print("识典 OCR 文件 %d 个" % len(files))

    all_pages = []
    hui = {}
    stat = collections.Counter()
    per_vol = []
    for fp in files:
        vol = int(re.match(r"(\d+)", os.path.basename(fp)).group(1))
        raw = parse(fp)
        pages = collections.OrderedDict()
        for pg, t in raw:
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
            pages.setdefault(pg, []).append(t2)
        pi = 0
        v_start = len(all_pages)
        for pg in sorted(pages):
            all_pages.append({"vol": vol, "pi": pi, "units": pages[pg]})
            pi += 1
        # 回目
        for p in all_pages[v_start:]:
            for u in p["units"]:
                m = HUI_TITLE.match(u)
                if m and len(u) <= 40:
                    n = cn2int(m.group(1))
                    if n in hui:
                        stat["hui_dup"] += 1
                        continue
                    hui[n] = {"vol": p["vol"], "pi": p["pi"], "title": u}
                    stat["hui"] += 1
        per_vol.append({"vol": vol, "book_pages": len(pages), "raw_paras": len(raw)})
        print("  卷%d：书页 %d｜原始段 %d" % (vol, len(pages), len(raw)))

    nums = sorted(hui)
    gaps = [n for n in range(nums[0], nums[-1] + 1) if n not in hui]
    n_units = sum(len(p["units"]) for p in all_pages)
    n_han = sum(len(HAN.findall(u)) for p in all_pages for u in p["units"])
    print("\n底稿 v3：%d 书页 / %d 单元 / %d 汉字" % (len(all_pages), n_units, n_han))
    print("回目 %d 条（%d..%d）｜缺号 %s" % (len(nums), nums[0], nums[-1], gaps))

    # 与 v2 底稿（RapidOCR 源）对照
    cmp2 = None
    if os.path.exists(V2_BASE):
        v2 = json.load(open(V2_BASE, encoding="utf-8"))
        v2_chars = 0
        v2_ch = 0
        v2_titles = set()
        for c in v2.get("chapters", []):
            for ln in c.get("paras", []):
                for u in ln:
                    v2_chars += len(HAN.findall(u))
            if c.get("title"):
                v2_titles.add(c["n"])
        v2_hui = len(v2.get("chapters", []))
        cmp2 = {"v2_chapters": v2_hui, "v2_han": v2_chars,
                "v3_han": n_han,
                "gain_han": n_han - v2_chars,
                "gain_pct": 100.0 * (n_han - v2_chars) / max(1, v2_chars),
                "v3_hui": len(nums)}
        print("\n与 v2 底稿（RapidOCR 源）对照：")
        print("  回目 %d → %d" % (v2_hui, len(nums)))
        print("  汉字 %d → %d（%+.1f%%）" % (v2_chars, n_han, cmp2["gain_pct"]))

    json.dump({"pages": all_pages}, open(a.out_base, "w", encoding="utf-8"),
              ensure_ascii=False)
    json.dump({str(k): v for k, v in sorted(hui.items())},
              open(a.out_hui, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    rep = {"n_files": len(files), "n_book_pages": len(all_pages), "n_units": n_units,
           "n_han": n_han, "n_hui": len(nums), "hui_gaps": gaps,
           "stat": dict(stat), "per_vol": per_vol, "cmp_v2": cmp2}
    json.dump(rep, open(a.report, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n  -> %s" % a.out_base)
    print("  -> %s" % a.out_hui)
    print("  -> %s" % a.report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
