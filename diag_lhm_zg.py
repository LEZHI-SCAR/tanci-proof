# -*- coding: utf-8 -*-
"""《榴花梦》誊印本(繁体影印 OCR) 与 晋江版 的同源度诊断。

要回答四个问题：
  Q1 誊印本 OCR 的**列读序**是正序还是倒序？（RapidOCR 对竖排古籍的检测框排序）
  Q2 s2t 归一后 K-gram 命中率到底是多少？
  Q3 逐字对齐后字符一致率多少？（衡量 OCR 讹字率）
  Q4 誊印本与 晋江版 是否同底本（内容顺序是否一致）？

这些结论决定「跨源标点迁移」这条路走不走得通。
"""
import os
import re
import sys
import json
import glob
import collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"

try:
    import opencc
    CC = opencc.OpenCC("s2t")
except Exception:
    CC = None

RE_HAN = re.compile(r"[一-鿿]")


def read(p):
    return open(p, encoding="utf-8", errors="ignore").read()


def s2t(s):
    return CC.convert(s) if CC else s


def han(s):
    return "".join(c for c in s if "一" <= c <= "鿿")


def strip_pages(s):
    return re.sub(r"=+\s*第\s*\d+\s*页\s*=+\n?", "", s)


def _num(p):
    m = re.match(r"(\d+)", os.path.basename(p))
    return int(m.group(1)) if m else 9999


def jj_files():
    d = os.path.join(NEWBOOK, "榴花梦晋江版")
    fs = [p for p in glob.glob(os.path.join(d, "*.txt"))
          if "全文" not in os.path.basename(p)]
    return sorted(fs, key=_num)


def zg_files():
    d = os.path.join(NEWBOOK, "榴花梦-李桂玉", "誊印全本")
    fs = [p for p in glob.glob(os.path.join(d, "*.txt"))
          if "附册" not in os.path.basename(p)]
    return sorted(fs, key=_num)


def main():
    # ---- 晋江版全文（简体 -> 繁）----
    parts = []
    for p in jj_files():
        parts.append(han(s2t(read(p))))
    jj = "".join(parts)
    print("晋江版 %d 字" % len(jj))

    idxs = {}
    for K in (3, 4, 5, 6, 8):
        idx = set()
        for i in range(len(jj) - K + 1):
            idx.add(jj[i:i + K])
        print("  K=%d 索引 %d" % (K, len(idx)))
        idxs[K] = idx

    # ---- 誊印本前 3 册 ----
    fs = zg_files()[:3]
    for p in fs:
        raw = read(p)
        pages = strip_pages(raw)
        # 保留行结构
        lines = [ln for ln in pages.split("\n") if RE_HAN.search(ln)]
        print("\n=== %s  原始行 %d ===" % (os.path.basename(p), len(lines)))
        print("  首行: %s" % lines[0][:40] if lines else "  (空)")

        # 各种读序假设
        variants = {
            "行正序": lines,
            "行倒序": lines[::-1],
        }
        # 逐页内的列序：RapidOCR 可能按 x 从小到大（应为从大到小）
        # 页内按 x 反序需要重新按页切
        paged = re.split(r"=+\s*第\s*\d+\s*页\s*=+", raw)
        per_page_rev = []
        for seg in paged:
            ls = [ln for ln in seg.split("\n") if RE_HAN.search(ln)]
            per_page_rev.extend(ls[::-1])
        variants["页内列倒序"] = per_page_rev
        variants["页内列倒序+页倒序"] = per_page_rev[::-1]

        for name, ls in variants.items():
            t = han(s2t("".join(ls)))
            for K in (4, 6):
                idx = idxs[K]
                hits = 0
                tot = 0
                for i in range(0, len(t) - K + 1, 3):
                    tot += 1
                    if t[i:i + K] in idx:
                        hits += 1
                rate = hits / max(1, tot)
                print("  %-16s K=%d 命中率 %.4f" % (name, K, rate))


if __name__ == "__main__":
    main()
