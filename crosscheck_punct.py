# -*- coding: utf-8 -*-
"""
双版本标点对照工具。

背景（实测结论）：
  晋江版 ↔ 1998版   86.5% 同源  -> **同一底本**，可互校
  晋江版 ↔ 誊印本    1.4% 同源  -> 不同底本，不可跨源迁移
  1998版 ↔ 誊印本    1.3% 同源  -> 同上

本工具在**同一底本的两个载体**上做字符级对齐，然后：
  1. 计算两版标点的一致率（衡量金标准本身的可靠性）
  2. 找出「两版都标了但类型不同」的位置（候选校对点）
  3. 找���「一版有标点另一版没有」的位置（候选漏标点）

输出可用于：
  - 评测集的「对照一致性」子指标
  - 训练数据净化（剔除标注噪声）
  - 人工复核清单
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
L2I = {c: i for i, c in enumerate(LABELS)}
RE_HAN = re.compile(r"[一-鿿]")
RE_PUNCT = re.compile(r"[，。！？]")

try:
    import opencc
    CC = opencc.OpenCC("s2t")
except Exception:
    CC = None


def read(p):
    return open(p, encoding="utf-8", errors="ignore").read()


def strip_pages(s):
    return re.sub(r"=+\s*第\s*\d+\s*页\s*=+\n?", "", s)


def tokenize_labeled(s):
    toks, labs = [], []
    for ch in s:
        if RE_PUNCT.match(ch):
            if toks:
                labs[-1] = L2I[ch]
        elif RE_HAN.match(ch):
            toks.append(ch)
            labs.append(0)
        elif ch == "\n":
            toks.append("\n")
            labs.append(0)
    return toks, labs


def _num(p):
    m = re.match(r"(\d+)", os.path.basename(p))
    return int(m.group(1)) if m else 9999


class KGramIndex:
    def __init__(self, text, K):
        self.K = K
        self.pos = collections.defaultdict(list)
        for i in range(len(text) - K + 1):
            self.pos[text[i:i + K]].append(i)

    def first_after(self, gram, lo, window):
        lst = self.pos.get(gram)
        if not lst:
            return -1
        j = bisect.bisect_left(lst, lo)
        if j >= len(lst):
            return -1
        p = lst[j]
        return p if p <= lo + window else -1


def anchor_chain(b_txt, index, K, window=500):
    """遍历 B，在 A 里找单调对应位置。返回 [(b_pos, a_pos)]。"""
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


def align_segment(a_txt, b_txt):
    """Levenshtein 对齐，返回 [(a_off, b_off, op)]，op in {'m','s'}。"""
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


def compare(a_txt, a_lab, b_txt, b_lab, index, K=6, window=500, max_seg=400):
    """在 A/B 共同区域上比较两版标点。

    返回 dict + 差异清单。
    """
    anchors = anchor_chain(b_txt, index, K, window)
    a_at_b = np.full(len(b_txt), -1, dtype=np.int64)   # A 的标签（映射到 B 位置）
    for k in range(len(anchors) - 1):
        b0, a0 = anchors[k]
        b1, a1 = anchors[k + 1]
        if b1 - b0 < 2 or a1 - a0 < 2:
            continue
        if b1 - b0 > max_seg or a1 - a0 > max_seg:
            continue
        ops = align_segment(a_txt[a0:a1], b_txt[b0:b1])
        for ai, bj, op in ops:
            if op == "m":
                a_at_b[b0 + bj] = a_lab[a0 + ai]
    mask = a_at_b >= 0
    pa = a_at_b[mask]
    pb = b_lab[:len(b_txt)][mask]
    both = int((mask).sum())
    if both == 0:
        return {"aligned": 0}
    # 两版都标了标点的位置
    sa = pa > 0
    sb = pb > 0
    tp = int((sa & sb).sum())
    same_type = int((pa[sa & sb] == pb[sa & sb]).sum())
    only_a = int((sa & ~sb).sum())
    only_b = int((~sa & sb).sum())
    diff = []
    idxs = np.where(mask)[0]
    for j in np.where(sa & sb & (pa != pb))[0]:
        diff.append({"b_pos": int(idxs[j]), "a": LABELS[pa[j]], "b": LABELS[pb[j]]})
    return {
        "aligned": both,
        "a_punct": int(sa.sum()),
        "b_punct": int(sb.sum()),
        "both_punct": tp,
        "type_same": same_type,
        "type_consistency": same_type / max(1, tp),
        "only_a": only_a,
        "only_b": only_b,
        "boundary_f1": 2 * tp / max(1, int(sa.sum()) + int(sb.sum())),
        "diffs": diff[:400],
        "n_diffs": len(diff),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--window", type=int, default=500)
    ap.add_argument("--limit", type=int, default=6)
    ap.add_argument("--out", default="work/lhm_crosscheck.json")
    args = ap.parse_args()

    # A = 晋江版, B = 1998版
    d = os.path.join(NEWBOOK, "榴花梦晋江版")
    fs = [p for p in glob.glob(os.path.join(d, "*.txt"))
          if "全文" not in os.path.basename(p)]
    fs = sorted(fs, key=_num)
    a_txt_parts, a_lab_parts = [], []
    for p in fs:
        t, l = tokenize_labeled(read(p))
        if len(t) < 500:
            continue
        a_txt_parts.append("".join(t))
        a_lab_parts.append(np.array(l, dtype=np.int64))
    a_txt = "".join(a_txt_parts)
    a_lab = np.concatenate(a_lab_parts)
    print("A 晋江版 %d 字 / %d 卷，标点 %d" % (len(a_txt), len(a_txt_parts),
                                          int((a_lab > 0).sum())))

    index = KGramIndex(a_txt, args.K)
    print("K=%d 索引 %d 条\n" % (args.K, len(index.pos)))

    f98 = sorted(glob.glob(os.path.join(NEWBOOK, "榴花梦（1998版全十册）", "*.txt")),
                 key=_num)

    agg = collections.Counter()
    all_diffs = []
    for i, p in enumerate(f98[:args.limit]):
        bt, bl = tokenize_labeled(strip_pages(read(p)))
        b_txt = "".join(bt)
        b_lab = np.array(bl, dtype=np.int64)
        r = compare(a_txt, a_lab, b_txt, b_lab, index, args.K, args.window)
        if not r.get("aligned"):
            print("  [%d] %s 无对齐" % (i + 1, os.path.basename(p)[:30]))
            continue
        print("  [%d/%d] %-30s 对齐 %7d 字 | 句界F1 %6.4f | 类型一致 %6.2f%% | "
              "仅A %5d 仅B %5d"
              % (i + 1, len(f98), os.path.basename(p)[:28], r["aligned"],
                 r["boundary_f1"], r["type_consistency"] * 100,
                 r["only_a"], r["only_b"]))
        for k in ("aligned", "a_punct", "b_punct", "both_punct", "type_same",
                  "only_a", "only_b"):
            agg[k] += r[k]
        all_diffs.extend(r["diffs"][:80])

    print("\n=== 汇总（前 %d 册）===" % min(args.limit, len(f98)))
    print("  对齐字符      %d" % agg["aligned"])
    print("  A版标点 %d / B版标点 %d" % (agg["a_punct"], agg["b_punct"]))
    print("  句界F1        %.4f" % (2 * agg["both_punct"] /
                                max(1, agg["a_punct"] + agg["b_punct"])))
    print("  类型一致率    %.2f%%" % (100.0 * agg["type_same"] /
                                  max(1, agg["both_punct"])))
    print("  仅A有标点 %d (%.2f%%)  仅B有标点 %d (%.2f%%)"
          % (agg["only_a"], 100.0 * agg["only_a"] / max(1, agg["a_punct"]),
             agg["only_b"], 100.0 * agg["only_b"] / max(1, agg["b_punct"])))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"agg": dict(agg), "diffs": all_diffs[:300]}, f,
                  ensure_ascii=False, indent=1)
    print("  -> %s" % args.out)


if __name__ == "__main__":
    main()
