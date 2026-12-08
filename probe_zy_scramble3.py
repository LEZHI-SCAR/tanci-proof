# -*- coding: utf-8 -*-
"""检验并逆向还原「双行小字交错」。

观察（回1 联句）：
  A(正确)  靜坐芸窗憶舊時 | 每尋閒緒寫新詞 | 縱橫彩筆揮濃墨 | 點綴幽情出巧思
            ^每列 5 字（竖排，一列 5 字）
  B(OCR)   思词臧書示 | 坐芸意憶時 | 每寻開新 | 横采華濃里 | 照缀幽情 | 書巧

观察 B 的结构：
  「坐芸意憶時」← A 的「坐芸」+「意憶時」？
  「思词臧書示」← A 的「思」「词」+「臧書示」？

假设（交错模型 M1）：
  A 每列 5 字，第 r 列 = A[5r:5r+5]
  竖排双行：每「横行」= 列 2r+1 与列 2r+2 并排
  OCR 把这一横行的 10 字按某种交错输出

  B 行1「思词臧書示」(5)  行2「坐芸意憶時」(5)
  A 列?： A[?]=「思」在 index 42? 让我用程序算

更一般的检验：对 A 的每一列 c（5 字），找 B 中与之字符集合最接近的片段；
并对 A 的「列对」(10 字) 做同样检验。
若「列对」匹配度远高于「单列」，说明交错单位是 10 字（一横行两列）。
"""
import os
import re
import sys
import glob
import collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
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


def raw_pages(p):
    raw = read(p)
    segs = re.split(r"=+\s*第\s*\d+\s*页\s*=+", raw)
    out = []
    for i, s in enumerate(segs):
        ls = [ln for ln in s.split("\n") if RE_HAN.search(ln)]
        out.append((i, ls))
    return out


A_LIANJU = "靜坐芸窗憶舊時每尋閒緒寫新詞縱橫彩筆揮濃墨點綴幽情出巧思論事可關忠孝事評詩原是拙愚詩知音未盡觀書興再續前文共玩之"


def main():
    fs = sorted(glob.glob(os.path.join(NEWBOOK, "再生緣_NLC892_抄本", "*.txt")), key=_num)
    pg = raw_pages(fs[0])
    B_lines = pg[3][1]
    B = "".join(B_lines)
    A = A_LIANJU

    print("A:", A)
    print()
    print("B 行:")
    for l in B_lines:
        print("   [%2d] %s" % (len(l), l))
    print()

    # --- 检验 1：A 的「列」与 B 的「行」是否逐位对应（顺序可能打乱）---
    print("=== 检验 1：A 每列(5字) 与 B 各行的字符重合 ===")
    cols = [A[i:i + 5] for i in range(0, len(A), 5)]
    for ci, c in enumerate(cols[:8]):
        cc = collections.Counter(c)
        scores = []
        for li, l in enumerate(B_lines):
            lc = collections.Counter(l)
            scores.append((sum((cc & lc).values()), li))
        scores.sort(reverse=True)
        print("  A列%-2d %-6s -> B行 %s" % (ci, c, [(v, "行%d:%s" % (li, B_lines[li])) for v, li in scores[:2]]))

    # --- 检验 2：A 的「列对」(10字) 与 B 的连续 10 字 ---
    print("\n=== 检验 2：A 每「列对」(10字) 与 B 连续 10 字的重合 ===")
    pairs = [A[i:i + 10] for i in range(0, len(A), 10)]
    for pi, p in enumerate(pairs[:6]):
        pc = collections.Counter(p)
        best = []
        for bi in range(0, len(B) - 9):
            bc = collections.Counter(B[bi:bi + 10])
            v = sum((pc & bc).values())
            best.append((v, bi))
        best.sort(reverse=True)
        print("  A对%-2d %-11s -> B@%-3d 重合%d  %s"
              % (pi, p, best[0][1], best[0][0], B[best[0][1]:best[0][1] + 10]))

    # --- 检验 3：B 的每一行（长度 L）与 A 的哪些等长片段最像 ---
    print("\n=== 检验 3：B 每行 -> A 中最像的等长片段（滑动） ===")
    for li, l in enumerate(B_lines[:10]):
        if len(l) < 3:
            continue
        lc = collections.Counter(l)
        best = (0, -1)
        for ai in range(0, len(A) - len(l) + 1):
            v = sum((lc & collections.Counter(A[ai:ai + len(l)])).values())
            if v > best[0]:
                best = (v, ai)
        print("  B行%-2d %-9s -> A@%-3d 重合%d/%d  %s"
              % (li, l, best[1], best[0], len(l), A[best[1]:best[1] + len(l)]))


if __name__ == "__main__":
    main()
