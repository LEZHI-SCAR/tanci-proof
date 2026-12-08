# -*- coding: utf-8 -*-
"""
标点迁移对齐器 v2 —— 把「人工标点版」的标点位置迁移到「无标点 OCR 版」。

用途：构造大规模评测集（分层）
    Tier A  晋江版（人工精校标点，简体）           —— 干净上限
    Tier B  1998版（简体排印，RapidOCR 出字+真标点）  —— OCR 噪声
    Tier C  誊印全本（繁体影印OCR，无标点）           —— 真实推理形态

金标准统一取晋江版；标签跨源迁移。

算法（修正 v1 的两个 bug）：
    1. 驱动方向：遍历 B（输入源），在 A（金标准）里找对应位置
    2. K-gram 索引存**全部位置列表**，用「二分找 >= last_a 的最近位置」
       保证锚点单调（v1 只存首次出现，重复短语会把链条打断）
    3. 锚点间做段内 Levenshtein DP（numpy 向量化），精确定位
    4. 只迁移 DP 判为「匹配」的字符上的标签；替换位不迁移
"""
import os
import re
import sys
import json
import glob
import argparse
import bisect
import collections

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"

LABELS = ["NONE", "，", "。", "？", "！"]
RE_HAN = re.compile(r"[一-鿿]")
RE_PUNCT = re.compile(r"[，。！？]")


def read(p):
    return open(p, encoding="utf-8", errors="ignore").read()


def strip_pages(s):
    return re.sub(r"=+\s*第\s*\d+\s*页\s*=+\n?", "", s)


def tokenize_labeled(s):
    """-> (字符流, 标签数组)。标点挂在它前一个字上；标点字本身不入流。"""
    toks, labs = [], []
    for ch in s:
        if RE_PUNCT.match(ch):
            if toks:
                labs[-1] = LABELS.index(ch)
        elif RE_HAN.match(ch):
            toks.append(ch)
            labs.append(0)
        elif ch == "\n":
            toks.append("\n")
            labs.append(0)
    return toks, labs


# ------------------------------------------------------------------ K-gram 索引
class KGramIndex:
    """K-gram -> 有序位置列表。"""

    def __init__(self, text, K):
        self.K = K
        self.pos = collections.defaultdict(list)
        for i in range(len(text) - K + 1):
            self.pos[text[i:i + K]].append(i)

    def next_after(self, gram, lo):
        """在 gram 的位置列表中找 >= lo 的最小位置，找不到返回 -1。"""
        lst = self.pos.get(gram)
        if not lst:
            return -1
        j = bisect.bisect_left(lst, lo)
        if j >= len(lst):
            return -1
        return lst[j]

    def first_after(self, gram, lo, window):
        """找 >= lo 且 <= lo+window 的最小位置。"""
        lst = self.pos.get(gram)
        if not lst:
            return -1
        j = bisect.bisect_left(lst, lo)
        if j >= len(lst):
            return -1
        p = lst[j]
        return p if p <= lo + window else -1


def anchor_chain(a_txt, b_txt, index, K, window=500):
    """遍历 B，在 A 中找单调递增的对应位置。返回 [(b_pos, a_pos)]。

    window 是「允许的 A 侧位置跳跃上限」：
      太小（64）-> 遇到偏移即断链，链只覆盖前 25%
      适中（500）-> 链覆盖 100%，锚点 6.3 万个
      太大（50000）-> 链会跳到远处误配，覆盖反而塌掉
    """
    anchors = []
    last_a = -1
    i = 0
    n = len(b_txt)
    while i <= n - K:
        gram = b_txt[i:i + K]
        if gram in index.pos:
            p = index.first_after(gram, last_a + 1, window)
            if p >= 0:
                anchors.append((i, p))
                last_a = p
                i += K
                continue
        i += 1
    return anchors


# ------------------------------------------------------------------ 段内 DP
def align_segment(a_txt, b_txt):
    """Levenshtein 对齐。返回 [(a_off, b_off, op)]，op in {'m','s'}（不含 indel）。"""
    n, m = len(a_txt), len(b_txt)
    if n == 0 or m == 0:
        return []
    INF = 10 ** 8
    dp = np.full((n + 1, m + 1), INF, dtype=np.int32)
    dp[:, 0] = np.arange(n + 1)
    dp[0, :] = np.arange(m + 1)
    A = np.frombuffer(a_txt.encode("utf-32-le"), dtype=np.uint32)
    B = np.frombuffer(b_txt.encode("utf-32-le"), dtype=np.uint32)
    for i in range(1, n + 1):
        eq = (A[i - 1] == B)
        prev = dp[i - 1]
        cur = dp[i]
        diag = prev[:m] + (~eq).astype(np.int32)
        up = prev[1:] + 1
        left = cur[:m] + 1
        cur[1:m + 1] = np.minimum(np.minimum(diag, up), left)
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if A[i - 1] == B[j - 1] else 1
            if dp[i, j] == dp[i - 1, j - 1] + cost:
                ops.append((i - 1, j - 1, "m" if cost == 0 else "s"))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i, j] == dp[i - 1, j] + 1:
            i -= 1
            continue
        j -= 1
    ops.reverse()
    return ops


def migrate(a_txt, a_lab, b_txt, index, K, max_seg=400, window=64):
    """把 a 的标点标签迁移到 b。返回 (y 数组, 迁移数, 锚点数)。"""
    anchors = anchor_chain(a_txt, b_txt, index, K, window=window)
    if len(anchors) < 2:
        return np.full(len(b_txt), -100, dtype=np.int64), 0, len(anchors)

    y = np.full(len(b_txt), -100, dtype=np.int64)
    migrated = 0
    for k in range(len(anchors) - 1):
        b0, a0 = anchors[k]
        b1, a1 = anchors[k + 1]
        if b1 - b0 < 2 or a1 - a0 < 2:
            continue
        if b1 - b0 > max_seg or a1 - a0 > max_seg:
            continue
        ops = align_segment(a_txt[a0:a1], b_txt[b0:b1])
        for ai, bj, op in ops:
            if op != "m":
                continue
            lab = a_lab[a0 + ai]
            if lab > 0:
                y[b0 + bj] = lab
                migrated += 1
    return y, migrated, len(anchors)


# ------------------------------------------------------------------ 数据源
def _num(p):
    m = re.match(r"(\d+)", os.path.basename(p))
    return int(m.group(1)) if m else 9999


def jj_segments():
    """晋江版分卷 -> [(文件名, 文本, 标签数组)]。含序与目录。"""
    d = os.path.join(NEWBOOK, "榴花梦晋江版")
    fs = [p for p in glob.glob(os.path.join(d, "*.txt"))
          if "全文" not in os.path.basename(p)]
    fs = sorted(fs, key=_num)
    out = []
    for p in fs:
        toks, labs = tokenize_labeled(read(p))
        if len(toks) < 500:
            continue
        out.append((os.path.basename(p), "".join(toks),
                    np.array(labs, dtype=np.int64)))
    return out


def src_files(kind):
    if kind == "98":
        d = os.path.join(NEWBOOK, "榴花梦（1998版全十册）")
        return sorted(glob.glob(os.path.join(d, "*.txt")), key=_num)
    if kind == "zg":
        d = os.path.join(NEWBOOK, "榴花梦-李桂玉", "誊印全本")
        return sorted([p for p in glob.glob(os.path.join(d, "*.txt"))
                       if "附册" not in os.path.basename(p)], key=_num)
    if kind == "jj":
        return [p for p, _, _ in jj_segments()]
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", choices=["98", "zg", "jj"], required=True)
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--max-seg", type=int, default=400)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit-files", type=int, default=0)
    ap.add_argument("--save-chars", action="store_true")
    args = ap.parse_args()

    segs = jj_segments()
    a_txt = "".join(s[1] for s in segs)
    a_lab = np.concatenate([s[2] for s in segs])
    print("金标准 A（晋江版，含序目录）%d 字，标点 %d"
          % (len(a_txt), int((a_lab > 0).sum())))

    index = KGramIndex(a_txt, args.K)
    print("K=%d 索引 %d 条" % (args.K, len(index.pos)))

    files = src_files(args.src)
    if args.limit_files:
        files = files[:args.limit_files]
    print("输入源 B: %s, %d 文件\n" % (args.src, len(files)))

    all_chars, all_y = [], []
    tot_mig = 0
    for i, p in enumerate(files):
        b_toks, _ = tokenize_labeled(strip_pages(read(p)))
        b_txt = "".join(b_toks)
        if len(b_txt) < 500:
            continue
        y, mig, na = migrate(a_txt, a_lab, b_txt, index, args.K,
                             args.max_seg, args.window)
        all_chars.extend(b_toks)
        all_y.extend(y.tolist())
        tot_mig += mig
        print("  [%3d/%3d] %-36s %7d 字  锚点 %6d  迁移标点 %6d  覆盖 %5.1f%%"
              % (i + 1, len(files), os.path.basename(p)[:34], len(b_txt), na,
                 mig, 100.0 * (y >= 0).mean()), flush=True)

    yv = np.array(all_y, dtype=np.int64)
    out = args.out or ("work/eval_lhm_%s.npz" % args.src)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if args.save_chars:
        np.savez_compressed(out, chars=np.array(all_chars, dtype=object), y=yv)
    else:
        np.savez_compressed(out, y=yv)
    print("\n落盘 %s：%d 字符，可对齐 %d (%.1f%%)，迁移标点 %d"
          % (out, len(all_chars), int((yv >= 0).mean() * len(yv)),
             100.0 * (yv >= 0).mean(), tot_mig))


if __name__ == "__main__":
    main()
