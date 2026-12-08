# -*- coding: utf-8 -*-
"""
D-⑮：子虛記 双源对校 v2（抄本 ←→ 中華書局排印本）

**两源**：
  · 抄本（手寫，繁體/俗體）：work/zixuji_ms_text.txt（964,961 字）——底本
  · 排印本（2014 中華書局點校本，横排有標點）：books/zixuji_pai/ocr/*.json ——參校
  ⇒ 排印本文字可靠，作**骨架**；抄本提供**字形**與**異文證據**
  ⇒ 與《榴花夢》《天雨花》同理：**異文入校記，正文恒等於排印本**

**卷次對齊**：
  排印本有「卷二十七思倾國才子赋無題…」这类**卷首題**；
  抄本按 ◇Pnnnn◇ 行序，含欄級結構。
  ⇒ 先按卷首題把排印本切卷，再與抄本對齊（避免 60+ 卷直接對齊的漂移）

用法：
  D:/Python/Python314/python.exe build_zixu_dual2.py
"""
import argparse
import collections
import difflib
import json
import os
import re
import sys

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
import twin_align as TA

WORK = os.path.join(BASE, "work")
OCR_DIR = os.path.join(BASE, "books", "zixuji_pai", "ocr")
MS_TXT = os.path.join(WORK, "zixuji_ms_text.txt")
OUT_TXT = os.path.join(WORK, "zixu_dual_base.txt")
OUT_TSV = os.path.join(WORK, "zixu_dual_yiwen_detail.tsv")
RPT = os.path.join(BASE, "logs", "zixu_dual_report.json")

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
# 卷首題：卷号 + 回目內容（「卷二十七思倾國才子赋無題射名圜英雄施巧計」）
VOL_RE = re.compile(r"^卷([一二三四五六七八九十百零〇]{1,4})(.*)$")
CN_NUM = "一二三四五六七八九十百零〇"


def cn2int(s):
    """中文數字 → int"""
    if not s:
        return None
    tot = 0
    cur = 0
    for ch in s:
        if ch == "十":
            cur = 10 if cur == 0 else cur * 10
            tot += cur
            cur = 0
        elif ch == "百":
            cur = 100 if cur == 0 else cur * 100
            tot += cur
            cur = 0
        elif ch == "〇":
            cur = 0
        else:
            d = CN_NUM.index(ch) + 1
            if cur and cur % 10 == 0:
                cur += d
            else:
                cur = d
    return tot + cur


def load_pai_pages():
    """排印本：頁 → items（按閱讀順序）"""
    files = sorted([f for f in os.listdir(OCR_DIR) if f.startswith("p") and f.endswith(".json")],
                   key=lambda x: int(x[1:6]))
    pages = []
    for f in files:
        d = json.load(open(os.path.join(OCR_DIR, f), encoding="utf-8"))
        txt = "".join((it.get("text") or "") for it in d.get("items", []))
        pages.append((f, txt))
    return pages


def split_vols(pages):
    """按卷首題切卷 → [(卷号, 該卷全文)]"""
    vols = []
    cur_no = None
    cur = []
    for f, txt in pages:
        # 頁內可能有多個卷首（目錄頁）⇒ 逐 item 檢查更準
        d = json.load(open(os.path.join(OCR_DIR, f), encoding="utf-8"))
        items = [(it.get("text") or "") for it in d.get("items", [])]
        for it in items:
            t = it.strip()
            m = VOL_RE.match(t)
            if m and len(t) <= 40:
                n = cn2int(m.group(1))
                if n and (cur_no is None or n != cur_no):
                    if cur_no is not None and cur:
                        vols.append((cur_no, "".join(cur)))
                    cur_no = n
                    cur = [t[len(m.group(1)) + 1:]]
                    continue
            cur.append(it)
        cur.append("\n")
    if cur_no is not None and cur:
        vols.append((cur_no, "".join(cur)))
    return vols


def load_ms():
    """抄本 OCR → 字符流"""
    s = open(MS_TXT, encoding="utf-8").read()
    lines = []
    for ln in s.split("\n"):
        ln = re.sub(r"^◇P\d+◇\[[^\]]*\]", "", ln.strip())
        if ln:
            lines.append(ln)
    return "".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ngram", type=int, default=6)
    a = ap.parse_args()

    pages = load_pai_pages()
    print("排印本 %d 页" % len(pages))
    vols = split_vols(pages)
    print("切出 %d 卷：%s ..." % (len(vols), [v[0] for v in vols[:12]]))

    pai_all = "".join(t for _, t in pages)
    ms = load_ms()
    print("排印本 %d 字（%d 汉字）｜抄本 %d 字（%d 汉字）"
          % (len(pai_all), len(HAN.findall(pai_all)), len(ms), len(HAN.findall(ms))))

    # 整书对齐（用汉字流）
    pai_h = "".join(HAN.findall(pai_all))
    ms_h = "".join(HAN.findall(ms))
    print("对齐用：排印 %d｜抄本 %d" % (len(pai_h), len(ms_h)))

    blocks = TA.block_align(ms_h, pai_h, n=a.ngram)
    print("分块 %d 段" % len(blocks))

    entries = []
    n_cov = 0
    n_glyph = 0
    pos = 0
    for (s0, s1, d0, d1) in blocks:
        sd = ms_h[s0:s1]
        dd = pai_h[d0:d1]
        if not sd and not dd:
            continue
        if not sd:
            for ch in dd:
                entries.append(("more", "", ch, pos)); pos += 1
            continue
        if not dd:
            for ch in sd:
                entries.append(("lack", ch, "", pos)); pos += 1
            continue
        sm = TA.norm_for_compare(sd)
        dm = TA.norm_for_compare(dd)
        m = difflib.SequenceMatcher(None, sm, dm, autojunk=False)
        for tag, i1, i2, j1, j2 in m.get_opcodes():
            ac, bc = sd[i1:i2], dd[j1:j2]
            if tag == "equal":
                for x, y in zip(ac, bc):
                    if x == y:
                        n_cov += 1; pos += 1
                    elif TA._t2s(x) == TA._t2s(y):
                        n_glyph += 1; n_cov += 1; pos += 1
                    else:
                        n_cov += 1; pos += 1
            else:
                L = min(len(ac), len(bc))
                for k in range(L):
                    x, y = ac[k], bc[k]
                    if x == y:
                        n_cov += 1
                    else:
                        entries.append(("sub", x, y, pos))
                    pos += 1
                for k in range(L, len(ac)):
                    entries.append(("lack", ac[k], "", pos)); pos += 1
                for k in range(L, len(bc)):
                    entries.append(("more", "", bc[k], pos)); pos += 1

    print("\n对齐覆盖 %d 汉字（%.1f%%）｜字形等价 %d"
          % (n_cov, 100.0 * n_cov / max(1, len(pai_h)), n_glyph))
    c = collections.Counter(e[0] for e in entries)
    print("异文：sub %d｜lack %d｜more %d" % (c["sub"], c["lack"], c["more"]))

    with open(OUT_TXT, "w", encoding="utf-8", newline="\n") as f:
        f.write(pai_all)
    print("写出正文骨架：%s（%.1f MB）" % (OUT_TXT, os.path.getsize(OUT_TXT) / 1048576))

    with open(OUT_TSV, "w", encoding="utf-8", newline="") as f:
        import csv as _csv
        w = _csv.writer(f, delimiter="\t")
        w.writerow(["分节", "类型", "排印本位置", "抄本字", "排印本字", "上下文(抄本侧)"])
        ms_chars = ms_h
        for typ, x, y, p in entries:
            lo = max(0, p - 8)
            cctx = ms_chars[lo: p + 8]
            w.writerow(["", typ, p, x, y, cctx])
    print("写出校记明细：%s（%.1f KB，%d 条）"
          % (OUT_TSV, os.path.getsize(OUT_TSV) / 1024, len(entries)))

    rep = {"pai_pages": len(pages), "vols": len(vols),
           "pai_han": len(pai_h), "ms_han": len(ms_h),
           "aligned": n_cov, "align_rate": round(100.0 * n_cov / max(1, len(pai_h)), 2),
           "glyph_equiv": n_glyph, "blocks": len(blocks),
           "yiwen": c["sub"], "lack": c["lack"], "more": c["more"]}
    os.makedirs(os.path.dirname(RPT), exist_ok=True)
    json.dump(rep, open(RPT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("报告：%s" % RPT)


if __name__ == "__main__":
    main()
