# -*- coding: utf-8 -*-
"""诊断：NLC892 / CADAL 抄本的**竖排列序**是否被打乱。

假设：OCR 逐个竖列输出，但列与列之间、或列内字符之间，
      可能存在错位/反序。需要从文本本身判断，而不是猜。

方法：用 A 源（晋江/陈端生，已知正确文本）做「滑动匹配」，
      观察 OCR 文本的最优对齐是否单调。若单调 -> 列序正确，
      只是个别字错；若出现大量回退 -> 列序被打乱。

具体：取 A 的一小段（如 60 字），在 OCR 文本里找最佳匹配窗口，
      逐字符算「A[i] 对应 OCR 中哪个位置」的轨迹，看轨迹的斜率。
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


def pages_of(p):
    raw = read(p)
    segs = re.split(r"=+\s*第\s*\d+\s*页\s*=+", raw)
    out = []
    for i, s in enumerate(segs):
        ls = [ln for ln in s.split("\n") if RE_HAN.search(ln)]
        out.append((i, "".join(ls)))
    return out


def source_text(files):
    parts, marks, pos = [], [], 0
    for p in files:
        for pno, t in pages_of(p):
            if not t:
                continue
            marks.append((os.path.basename(p), pno, pos))
            parts.append(t)
            pos += len(t)
    return "".join(parts), marks


def best_window(needle, hay, maxwin=30):
    """在 hay 中找 needle 的最佳匹配窗口（允许偏移），返回 (起点, 误差)。"""
    n, m = len(needle), len(hay)
    if n == 0 or m < n:
        return -1, 99
    best, besterr = -1, 99
    # 用 4 字窗口滑过 hay，统计与 needle 的最佳对齐误差
    for s in range(0, m - n + 1):
        if hay[s:s + 4] != needle[:4] and hay[s:s + 4] != needle[-4:]:
            continue
        err = 0
        for k in range(n):
            if hay[s + k] != needle[k]:
                err += 1
                if err >= besterr:
                    break
        if err < besterr:
            besterr, best = err, s
            if err == 0:
                break
    return best, besterr


def main():
    rawA = read(os.path.join(NEWBOOK, "再生缘-陈端生.txt"))
    A_txt = han(s2t(rawA))
    i = A_txt.find("第一回")
    # 正文起点：用「東鬥君雲霄被謫」这个回目
    j = A_txt.find("東鬥君雲霄被謫")
    A_body = A_txt[j:]
    print("A 正文起点 @%d，正文 %d 字" % (j, len(A_body)))

    bf = sorted(glob.glob(os.path.join(NEWBOOK, "再生緣_NLC892_抄本", "*.txt")), key=_num)
    cf = sorted(glob.glob(os.path.join(NEWBOOK, "再生緣全傳_CADAL_IA", "*.txt")), key=_num)

    for label, files in (("B_NLC892", bf), ("C_CADAL", cf)):
        txt, marks = source_text(files)
        print("\n########## %s  %d 字 ##########" % (label, len(txt)))
        # 在 A 正文里取 6 段 40 字样本
        for off in (0, 3000, 10000, 30000, 60000, 120000):
            if off + 40 > len(A_body):
                break
            needle = A_body[off:off + 40]
            # 精确找
            p = txt.find(needle)
            if p >= 0:
                print("  A@%-7d 精确命中 @%d" % (off, p))
                continue
            # 允许 4 字错配：找最长公共前缀式匹配
            best, berr = -1, 99
            for L in (16, 12, 10, 8, 6):
                for head in range(0, 40 - L):
                    q = txt.find(needle[head:head + L])
                    if q >= 0:
                        # 推算起点
                        est = q - head
                        # 验证尾部
                        tail_ok = 0
                        for k in range(40 - 1, -1, -1):
                            if 0 <= est + k < len(txt) and txt[est + k] == needle[k]:
                                tail_ok += 1
                            else:
                                break
                        err = (40 - L) + (40 - tail_ok)
                        if err < berr:
                            berr, best = err, est
                if best >= 0:
                    break
            if best >= 0:
                seg = txt[best:best + 40]
                same = sum(1 for a, b in zip(needle, seg) if a == b)
                print("  A@%-7d 近似 @%-8d 误差 %2d  一致 %2d/40" % (off, best, berr, same))
                print("      A: %s" % needle)
                print("      O: %s" % seg)
            else:
                print("  A@%-7d 未找到" % off)


if __name__ == "__main__":
    main()
