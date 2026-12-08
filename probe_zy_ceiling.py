# -*- coding: utf-8 -*-
"""《再生缘》抄本 OCR 的**对齐上限**测定。

要回答一个决定性问题：
    「精校本(A) 的人工标点」能否可靠地迁移到「抄本 OCR(B/C)」上？

如果字符级对齐的**上限**（用最理想的对齐算法能达到的一致率）都很低，
那么「用精校标点监督抄本 OCR」这条路在数据层面就不成立，
应该把《再生缘》精校本当作**独立的繁体训练语料**（s2t 后）而不是迁移源。

测定方法（三种上界）：
  U1 位置投票上界：对 B 的每个字符，找 A 中同字符的最近位置，
     统计「B 中能在 A 中找到同字符且距离合理的比例」
  U2 序列比对上界：用 difflib.SequenceMatcher（O(ND)，慢但最优）
     在 2000 字窗口上做，算字符一致率
  U3 随机片段上界：取 A 的随机 40 字片段，在 B 中找最佳匹配，
     统计最高一致率 —— 这就是「A 的句子在 B 中能被识别多好」
"""
import os
import re
import sys
import glob
import json
import time
import random
import difflib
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


def load_a():
    rawA = read(os.path.join(NEWBOOK, "再生缘-陈端生.txt"))
    return han(s2t(rawA))


def main():
    A = load_a()
    print("A %d 字" % len(A))

    for label, path in (("B_NLC892", os.path.join(BASE, "work", "zyB_clean2.txt")),
                        ("C_CADAL", os.path.join(BASE, "work", "zyC_clean2.txt"))):
        B = open(path, encoding="utf-8").read()
        print("\n########## %s  %d 字 ##########" % (label, len(B)))

        # ---- U1 字符集合覆盖率 ----
        Aset = collections.Counter(A)
        Bset = collections.Counter(B)
        common = sum((Aset & Bset).values())
        print("U1 字符多重集交集 %d / B %d = %.4f" % (common, len(B), common / len(B)))

        # ---- U2 序列比对上界（滑动窗口）----
        t0 = time.time()
        random.seed(11)
        probes = []
        for _ in range(20):
            s = random.randrange(0, len(A) - 60)
            probes.append((s, A[s:s + 60]))
        scores = []
        for s, p in probes:
            # 用 difflib 的 real_quick_ratio 快速找到候选，再精算
            sm = difflib.SequenceMatcher(None, p, B, autojunk=False)
            blocks = sm.get_matching_blocks()
            matched = sum(b.size for b in blocks)
            scores.append(matched / len(p))
        scores.sort()
        print("U2 A随机40~60字片段在 B 中的最佳一致率: 中位 %.4f  10%%分位 %.4f  最高 %.4f"
              % (scores[len(scores) // 2], scores[len(scores) // 10], scores[-1]))
        print("   （耗时 %.1fs）" % (time.time() - t0))

        # ---- U3 同源判定：能否在 B 中定位 A 的整句 ----
        # 取 A 中 12 字片段，看 B 里是否存在「>=10 字相同且顺序一致」的窗口
        hit12 = 0
        for s, p in probes[:10]:
            found = False
            for k in range(0, len(B) - 12, 1):
                w = B[k:k + 12]
                same = sum(1 for x, y in zip(p[:12], w) if x == y)
                if same >= 10:
                    found = True
                    break
            hit12 += found
        print("U3 A 的 12 字片段在 B 中能找到 >=10 字连续对应的: %d / 10" % hit12)


if __name__ == "__main__":
    main()
