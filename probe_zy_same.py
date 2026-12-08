# -*- coding: utf-8 -*-
"""《再生缘》三源同源度与体量实测。

A = 再生缘-陈端生.txt   （简体，人工精校标点）-> 金标准
B = NLC892 抄本 OCR      （繁体竖排小字本，20 册）
C = CADAL 再生緣全傳 OCR （繁体竖排小字本，40 册）

报告：各源总字数 / 空页率 / 与 A 的 K-gram 命中率 / 抽样文本
"""
import os
import re
import sys
import glob
import json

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


def _num(p):
    m = re.search(r"(\d+)", os.path.basename(p))
    return int(m.group(1)) if m else 9999


def pages_of(p):
    raw = read(p)
    segs = re.split(r"=+\s*第\s*\d+\s*页\s*=+", raw)
    out = []
    for i, s in enumerate(segs):
        ls = [ln for ln in s.split("\n") if RE_HAN.search(ln)]
        out.append((i, "".join(ls)))
    return out


def source_stats(files, label, A, Ks=(4, 6, 8)):
    idxs = {}
    for K in Ks:
        s = set()
        for i in range(len(A) - K + 1):
            s.add(A[i:i + K])
        idxs[K] = s
    total = 0
    empty = 0
    npages = 0
    alltxt = []
    for p in files:
        for pno, t in pages_of(p):
            npages += 1
            if not RE_HAN.search(t):
                empty += 1
                continue
            total += len(t)
            alltxt.append(t)
    B = "".join(alltxt)
    print("\n=== %s ===" % label)
    print("  文件 %d  页 %d  有字页 %d  空页 %d (%.1f%%)"
          % (len(files), npages, npages - empty, empty, 100.0 * empty / npages))
    print("  总字 %d" % total)
    for K in Ks:
        hits = 0
        tot = 0
        step = 3
        for i in range(0, len(B) - K + 1, step):
            tot += 1
            if B[i:i + K] in idxs[K]:
                hits += 1
        print("  K=%d 命中率 %.4f  (%d/%d)" % (K, hits / max(1, tot), hits, tot))
    return B, total, empty, npages


def main():
    # A
    rawA = read(os.path.join(NEWBOOK, "再生缘-陈端生.txt"))
    # 正文从第一回开始
    i = rawA.find("第一回")
    A_all = han(s2t(rawA))
    A_pos = han(s2t(rawA[i:]))
    print("A(再生缘-陈端生.txt) 全书 %d 字；正文(自第一回) %d 字" % (len(A_all), len(A_pos)))

    # 用全书做索引命中率会偏高，正文版更严格 —— 两者都报
    bf = sorted(glob.glob(os.path.join(NEWBOOK, "再生緣_NLC892_抄本", "*.txt")), key=_num)
    cf = sorted(glob.glob(os.path.join(NEWBOOK, "再生緣全傳_CADAL_IA", "*.txt")), key=_num)

    print("\n############ 以 A 全书为索引 ############")
    source_stats(bf, "B  NLC892抄本", A_all)
    source_stats(cf, "C  CADAL全傳", A_all)

    # 抽样
    print("\n=== 抽样：各源开头 200 字 ===")
    for p in bf[:1] + cf[:1]:
        b = han(s2t("".join(t for _, t in pages_of(p))))
        print("\n[%s]" % os.path.basename(p))
        print("  ", b[:200])
    print("\n[A 正文开头 200 字]")
    print("  ", A_pos[:200])


if __name__ == "__main__":
    main()
