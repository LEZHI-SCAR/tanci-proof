# -*- coding: utf-8 -*-
"""诊断 v3：B 源的「行内拆分」是否可逆。

观察（B 第1册 页3-4）：
    [4] 思词臧書示
    [5] 坐芸意憶時
    [4] 每寻開新
    [5] 横采華濃里
A 回1 联句：「静坐芸窗忆旧时，每寻闲绪写新词。纵横彩笔挥浓墨，点缀幽情出巧思。」

B 页3 拼起来：思词臧書示坐芸意憶時每寻開新横采華濃里照缀幽情書巧
A 联句  ：静坐芸窗忆旧时每寻闲绪写新词纵横彩笔挥浓墨点缀幽情出巧思

对比（逐列看）：
  A 静坐芸窗憶舊時  ←→ B 「坐芸意憶時」+「思词臧書示」
  A 憶舊時 每尋閒緒 ←→ B 「每寻開新」
  A 寫新詞 縱橫彩筆 ←→ B 「横采華濃里」
  A 揮濃墨 點綴幽情 ←→ B 「照缀幽情」
  A 出巧思           ←→ B 「書巧」

=> B 的每一「行」其实是 **A 的两列交错**！
   B「坐芸意憶時」= A 的「坐芸」(列1) + 「意憶時」(列2) 混合？
   更像：OCR 按 x 坐标排序时，**双行小字的两个半行被交错混排**。

假设：B 的行 = 把「双行夹注」的一行（本应是 2 列 x 5 字 = 10 字）
      OCR 把它拆成 2-9 字的片段，且顺序是：
        [列1的后半] [列2的前半] [列1的前半] [列2的后半] ...

需要：用 A 的联句做「乱序对齐」，找出 B 的字符排列规则。
"""
import os
import re
import sys
import glob
import json
import itertools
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
    ls = raw_pages(fs[0])[3][1]   # 页3（索引 0 是"页0"占位）
    B = "".join(ls)
    print("B 页3 拼接 (%d 字): %s" % (len(B), B))
    print()
    A = A_LIANJU
    print("A 联句 (%d 字): %s" % (len(A), A))
    print()

    # 假设 B 是 A 的一个「乱序排列 + 少量错字」
    # 先做字符多重集比较
    ca, cb = collections.Counter(A), collections.Counter(B)
    common = sum((ca & cb).values())
    print("字符多重集交集: %d / B:%d" % (common, len(B)))

    # 找出 B 中每个字符在 A 中的可能位置，做「位置投票」
    posmap = collections.defaultdict(list)
    for i, ch in enumerate(A):
        posmap[ch].append(i)
    votes = collections.Counter()
    for i, ch in enumerate(B):
        for p in posmap.get(ch, ()):
            votes[p] += 1
    top = votes.most_common(12)
    print("位置投票 top:", top)

    # 逐字在 A 中的位置序列（取首个）
    seq = []
    for i, ch in enumerate(B):
        p = posmap.get(ch)
        seq.append(p[0] if p else -1)
    print()
    print("B 每字在 A 中的首个位置序列:")
    print("  ", seq)
    d = [seq[i + 1] - seq[i] for i in range(len(seq) - 1)]
    print("  相邻差:", d)
    print()

    # 检验「双行交错」假设：A 每 10 字 = 一行（B 的行）；
    # B 的一行(原版式的一横行)由 A 的第 2r+1 列和第 2r+2 列组成，
    # OCR 把它们交错输出。
    print("=== 检验：B 是否为 A 的「每行两列交错」 ===")
    for rowchars in (5, 6, 7, 8, 9, 10):
        # A 切成行，每行 rowchars 字
        rows = [A[i:i + rowchars] for i in range(0, len(A), rowchars)]
        # B 的字符应该来自 A 的行，但行内顺序被打乱
        # 检查：把 B 按 rowchars 切块，看每块的字符集与 A 某块的交集
        best = []
        for bi in range(0, len(B) - rowchars + 1, rowchars):
            bblk = B[bi:bi + rowchars]
            bi_set = collections.Counter(bblk)
            bestj, bestv = -1, 0
            for ai, arow in enumerate(rows):
                v = sum((bi_set & collections.Counter(arow)).values())
                if v > bestv:
                    bestv, bestj = v, ai
            best.append((bi // rowchars, bestj, bestv))
        avg = sum(v for _, _, v in best) / max(1, len(best))
        print("  rowchars=%2d  平均字符重合 %.2f/%d" % (rowchars, avg, rowchars))
        if rowchars in (5, 10):
            print("     前 8 块 -> A 块号:", [(a, b, v) for a, b, v in best[:8]])


if __name__ == "__main__":
    main()
