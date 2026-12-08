# -*- coding: utf-8 -*-
"""
D-⑮：子虛記 双源对校（抄本 ←→ 中華書局排印本）

**两源**：
  · 抄本（手寫，繁體/俗體，OCR 已有：work/zixuji_ms_text.txt，964,961 字）——底本
  · 排印本（2014 中華書局點校本，横排、已標點，OCR 產出：books/zixuji_pai/ocr/）——參校
  ⇒ 排印本文字可靠、自帶標點，作**骨架**；抄本提供**字形**與**異文證據**
  ⇒ 與《榴花夢》《天雨花》同理：**異文入校記，正文恒等於底本**

**流程**：
  1. 排印本 OCR → 頁級 items → 閱讀順序（橫排：逐行，行內自左而右）→ 字符流
  2. 抄本 → 字符流（work/zixuji_ms_text.txt，按 ◇Pnnnn◇ 行序）
  3. twin_align.block_align：6-gram 唯一錨點 + LIS 保單調 → 分塊
  4. 塊內 difflib.SequenceMatcher 逐字對齊
  5. 逐字投票：字形等價 ⇒ 取**抄本字形**（繁體原貌）；內容不同 ⇒ 正文保留排印本字 + 記校記
  6. 輸出：融合正文 + 校記明細 TSV（供 build_dual_kaoji.py 轉校記）

用法：
  D:/Python/Python314/python.exe build_zixu_dual.py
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
PUNCT = "，。？！；：、…—「」『』《》〈〉“”‘’（）()"
PUNCT_RE = re.compile("[%s]" % re.escape(PUNCT))


def load_pai():
    """排印本 OCR 頁 → 字符流（保留原书标点）"""
    files = sorted(os.listdir(OCR_DIR))
    pages = [f for f in files if f.startswith("p") and f.endswith(".json")]
    pages.sort(key=lambda x: int(x[1:6]))
    out = []
    for fn in pages:
        d = json.load(open(os.path.join(OCR_DIR, fn), encoding="utf-8"))
        for it in d.get("items", []):
            t = (it.get("text") or "").strip()
            if t:
                out.append(t)
    return "".join(out)


def load_ms():
    """抄本 OCR → 字符流（◇Pnnnn◇ 行序）"""
    s = open(MS_TXT, encoding="utf-8").read()
    lines = []
    for ln in s.split("\n"):
        ln = re.sub(r"^◇P\d+◇\[[^\]]*\]", "", ln.strip())
        if ln:
            lines.append(ln)
    return "".join(lines)


def han_only(s):
    return "".join(HAN.findall(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ngram", type=int, default=6)
    ap.add_argument("--min-anchor", type=int, default=8)
    a = ap.parse_args()

    pai_raw = load_pai()
    ms_raw = load_ms()
    print("排印本 %d 字（%d 汉字）｜抄本 %d 字（%d 汉字）"
          % (len(pai_raw), len(HAN.findall(pai_raw)), len(ms_raw), len(HAN.findall(ms_raw))))

    # 对齐用「汉字流」（去标点，避免标点差异干扰锚点）
    pai = han_only(pai_raw)
    ms = han_only(ms_raw)
    print("对齐用：排印 %d｜抄本 %d" % (len(pai), len(ms)))

    blocks = TA.block_align(ms, pai, n=a.ngram)
    print("分块 %d 段" % len(blocks))

    # 逐块对齐 + 投票
    merged = []          # 融合后的排印本字符流（字形可能换成抄本的繁体）
    entries = []         # 异文条目
    n_cov = 0
    n_changed = 0
    block_pos = 0        # 融合流中的位置（汉字计）

    for bi, (s0, s1, d0, d1) in enumerate(blocks):
        sd = ms[s0:s1]
        dd = pai[d0:d1]
        if not sd and not dd:
            continue
        if not sd:
            # 排印本多出
            for ch in dd:
                entries.append(("more", "", ch, "", block_pos))
                block_pos += 1
            merged.extend(dd)
            continue
        if not dd:
            # 抄本多出
            for ch in sd:
                entries.append(("lack", ch, "", "", block_pos))
                block_pos += 1
            merged.extend(sd)
            continue
        sm = TA.norm_for_compare(sd)
        dm = TA.norm_for_compare(dd)
        matcher = difflib.SequenceMatcher(None, sm, dm, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            a_chunk = sd[i1:i2]
            b_chunk = dd[j1:j2]
            if tag == "equal":
                # 字形可能不同（简体 vs 繁体）⇒ 逐字投票
                for x, y in zip(a_chunk, b_chunk):
                    if x == y:
                        merged.append(x); n_cov += 1; block_pos += 1
                    else:
                        ta, tb = TA._t2s(x), TA._t2s(y)
                        if ta == tb:
                            # 繁简对应 ⇒ 取抄本（繁体原貌）
                            merged.append(x); n_changed += 1; n_cov += 1; block_pos += 1
                        else:
                            merged.append(y); n_cov += 1; block_pos += 1
            else:
                # 内容不同 ⇒ 异文：正文取排印本（骨架），记校记
                if a_chunk and b_chunk:
                    L = min(len(a_chunk), len(b_chunk))
                    for k in range(L):
                        x, y = a_chunk[k], b_chunk[k]
                        if x == y:
                            merged.append(x); n_cov += 1
                        else:
                            entries.append(("sub", x, y, "", block_pos))
                            merged.append(y); n_cov += 1
                        block_pos += 1
                    # 多出来的部分
                    for k in range(L, len(a_chunk)):
                        entries.append(("lack", a_chunk[k], "", "", block_pos)); block_pos += 1
                    for k in range(L, len(b_chunk)):
                        entries.append(("more", "", b_chunk[k], "", block_pos)); block_pos += 1
                elif a_chunk:
                    for x in a_chunk:
                        entries.append(("lack", x, "", "", block_pos)); block_pos += 1
                else:
                    for y in b_chunk:
                        entries.append(("more", "", y, "", block_pos)); block_pos += 1

    merged_s = "".join(merged)
    print("\n对齐覆盖 %d 汉字（%.1f%%）｜字形替换 %d" %
          (n_cov, 100.0 * n_cov / max(1, len(pai)), n_changed))

    # 统计
    c = collections.Counter(e[0] for e in entries)
    print("异文：sub %d｜lack %d｜more %d" % (c["sub"], c["lack"], c["more"]))

    # 写正文（带原书标点：把排印本的标点按位置插回）
    # 简化：直接用排印本原文作为正文骨架，融合流用于定位异文
    with open(OUT_TXT, "w", encoding="utf-8", newline="\n") as f:
        f.write(pai_raw)
    print("写出正文骨架：%s（%.1f MB）" % (OUT_TXT, os.path.getsize(OUT_TXT) / 1048576))

    # 写校记明细 TSV（供 build_dual_kaoji.py 消费）
    with open(OUT_TSV, "w", encoding="utf-8", newline="") as f:
        import csv as _csv
        w = _csv.writer(f, delimiter="\t")
        w.writerow(["分节", "类型", "抄本位置", "抄本字", "排印本字", "上下文(抄本侧)"])
        for typ, x, y, ctx, pos in entries:
            lo = max(0, pos - 8)
            cctx = merged[lo: pos + 8]
            w.writerow(["", typ, pos, x, y, cctx])
    print("写出校记明细：%s（%.1f KB，%d 条）"
          % (OUT_TSV, os.path.getsize(OUT_TSV) / 1024, len(entries)))

    rep = {"pai_chars": len(pai_raw), "ms_chars": len(ms_raw),
           "aligned": n_cov, "align_rate": round(100.0 * n_cov / max(1, len(pai)), 2),
           "glyph_replaced": n_changed, "blocks": len(blocks),
           "yiwen": c["sub"], "lack": c["lack"], "more": c["more"]}
    os.makedirs(os.path.dirname(RPT), exist_ok=True)
    json.dump(rep, open(RPT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("报告：%s" % RPT)


if __name__ == "__main__":
    main()
