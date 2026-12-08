# -*- coding: utf-8 -*-
"""诊断：竖排列的**列长**与**行内顺序**。

LCS 轨迹显示 d 从 0 跳到 -9 再回 -1，暗示列长约 10 字。
关键：**OCR 的每一行就是一个竖列**，行内字符应当自上而下（正确），
但**行的输出顺序**可能不是从右到左。

验证：
  1. 统计每页每行的字符数分布 -> 推断列长
  2. 对同一页，把「行正序」与「行倒序」分别与 A 做匹配，看哪个对
  3. 检查行内是否有「自下而上」的情况
"""
import os
import re
import sys
import glob
import json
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


def main():
    # 行长分布
    for label, d in (("B_NLC892", "再生緣_NLC892_抄本"),
                     ("C_CADAL", "再生緣全傳_CADAL_IA")):
        fs = sorted(glob.glob(os.path.join(NEWBOOK, d, "*.txt")), key=_num)
        lens = collections.Counter()
        npage = 0
        for p in fs[:6]:
            for pno, ls in raw_pages(p):
                npage += 1
                for l in ls:
                    lens[len(l)] += 1
        print("\n=== %s 行长分布（前 %d 册 / %d 页）===" % (label, 6, npage))
        for k, v in lens.most_common(12):
            print("   %3d 字 : %5d 行" % (k, v))

    # 具体页的行内容（B 第1册 的正文页）
    print("\n=== B 第1册 逐页行内容（前 12 个有字页）===")
    fs = sorted(glob.glob(os.path.join(NEWBOOK, "再生緣_NLC892_抄本", "*.txt")), key=_num)
    shown = 0
    for pno, ls in raw_pages(fs[0]):
        if len(ls) < 3:
            continue
        shown += 1
        print("--- 页%d (%d 行) ---" % (pno, len(ls)))
        for l in ls:
            print("    [%2d] %s" % (len(l), l))
        if shown >= 6:
            break

    print("\n=== C 第1册 逐页行内容（前 6 个有字页）===")
    fs = sorted(glob.glob(os.path.join(NEWBOOK, "再生緣全傳_CADAL_IA", "*.txt")), key=_num)
    shown = 0
    for pno, ls in raw_pages(fs[0]):
        if len(ls) < 3:
            continue
        shown += 1
        print("--- 页%d (%d 行) ---" % (pno, len(ls)))
        for l in ls:
            print("    [%2d] %s" % (len(l), l))
        if shown >= 4:
            break


if __name__ == "__main__":
    main()
