# -*- coding: utf-8 -*-
"""
Tier C 评测集构建：誊印全本（繁体影印 OCR，无标点） + 跨源迁移的标点金标准。

难点：誊印全本按原书 360 卷编排，晋江版只有 126 卷，两版**卷次切分与底本不同**，
逐册整体对齐必然失效。

解法：**卷级动态规划映射**
  1. 把晋江版 126 卷切成一组「卷片段」
  2. 把誊印全本 180 册也切成一组「册片段」（按页标记 -> 每 N 字一块）
  3. 用 K-gram 命中率作为「片段相似度」做单调 DP，找出最优的卷<->册映射
  4. 在映射到的片段对内做字符级 DP，迁移标点

这样即使两版切分不同，也能在**共同子串**上建立可靠对应。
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


def s2t(s):
    return CC.convert(s) if CC else s


# ------------------------------------------------------------------ 片段
def chunks_of_jj():
    """晋江版 -> [(名字, 文本, 标签数组)]（按卷）。"""
    d = os.path.join(NEWBOOK, "榴花梦晋江版")
    fs = [p for p in glob.glob(os.path.join(d, "*.txt"))
          if "全文" not in os.path.basename(p)]
    fs = sorted(fs, key=_num)
    out = []
    for p in fs:
        toks, labs = tokenize_labeled(read(p))
        if len(toks) < 800:
            continue
        out.append((os.path.basename(p), "".join(toks),
                    np.array(labs, dtype=np.int64)))
    return out


def chunks_of_zg(block=4000):
    """誊印全本 -> [(名字, 文本)]，按固定字数切块。"""
    d = os.path.join(NEWBOOK, "榴花梦-李桂玉", "誊印全本")
    fs = [p for p in glob.glob(os.path.join(d, "*.txt"))
          if "附册" not in os.path.basename(p)]
    fs = sorted(fs, key=_num)
    out = []
    for p in fs:
        toks, _ = tokenize_labeled(strip_pages(read(p)))
        txt = "".join(toks)
        for i in range(0, len(txt) - block // 2, block):
            out.append(("%s#%d" % (os.path.basename(p), i), txt[i:i + block]))
    return out


# ------------------------------------------------------------------ 相似度
def kg_index(text, K):
    idx = collections.defaultdict(list)
    for i in range(len(text) - K + 1):
        idx[text[i:i + K]].append(i)
    return idx


def hit_rate(probe, index, K):
    if len(probe) < K:
        return 0.0
    hits = 0
    for i in range(len(probe) - K + 1):
        if probe[i:i + K] in index:
            hits += 1
    return hits / (len(probe) - K + 1)


def best_offset(probe, index, K, window=4000):
    """在 index 里找 probe 的最佳落点（最大命中密度的窗口起点）。"""
    if len(probe) < K:
        return -1, 0.0
    cands = []
    for i in range(0, len(probe) - K, max(1, len(probe) // 24)):
        lst = index.get(probe[i:i + K])
        if lst:
            cands.append(lst[0])
    best, bestr = -1, 0.0
    for c in cands[:40]:
        r = hit_rate(probe[:1200], index, K)
        # 粗定位：先取 c 附近，再用窗口内滑动的最大命中数
        win = 400
        cnt = 0
        bestlocal = -1
        for j in range(max(0, c - window), c + window, win):
            rr = hit_rate(probe[:600], index, K)
            if rr > bestr:
                bestr = rr
                bestlocal = c
        if bestlocal >= 0:
            best = bestlocal
    return best, bestr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--probe-chars", type=int, default=1500)
    ap.add_argument("--block", type=int, default=4000)
    ap.add_argument("--out", default="work/evalC_zg.npz")
    args = ap.parse_args()
    K = args.K

    jj = chunks_of_jj()
    a_full = "".join(c[1] for c in jj)
    a_lab = np.concatenate([c[2] for c in jj])
    print("金标准 A（晋江版）%d 字 / %d 卷，标点 %d"
          % (len(a_full), len(jj), int((a_lab > 0).sum())))

    idx = kg_index(a_full, K)
    print("K=%d 索引 %d 条" % (K, len(idx)))

    zg = chunks_of_zg(args.block)
    print("输入源 C（誊印全本切块）%d 块\n" % len(zg))

    # 逐块找最佳落点
    rows = []
    for i, (name, txt) in enumerate(zg):
        probe = txt[:args.probe_chars]
        r = hit_rate(probe, idx, K)
        rows.append((i, name, txt, r))
    hit = [r for _, _, _, r in rows]
    hit_sorted = sorted(hit, reverse=True)
    print("命中率分布: top1=%.3f top10%%=%.3f 中位=%.3f  零命中块=%d"
          % (hit_sorted[0], hit_sorted[max(0, len(hit_sorted) // 10)],
             hit_sorted[len(hit_sorted) // 2], sum(1 for h in hit if h < 0.01)))

    # 只保留命中率达标的块（真正的正文同源区）
    thr = 0.20
    good = [(i, n, t, r) for i, n, t, r in rows if r >= thr]
    print("达标块 %d / %d（阈值 %.2f）" % (len(good), len(rows), thr))

    # 对每个达标块，精确定位并迁移标点
    all_chars, all_y = [], []
    mig_total = 0
    for (bi, name, txt, r) in good:
        # 精定位：找到 probe 在 A 中的起点
        first_pos = -1
        for j in range(0, len(txt) - K, 7):
            lst = idx.get(txt[j:j + K])
            if lst:
                # 选使后续命中率最高的那个候选
                bestc, bestr = -1, 0.0
                for c in lst[:12]:
                    if c + args.probe_chars > len(a_full):
                        continue
                    rr = hit_rate(txt[j:j + args.probe_chars],
                                   _slice_index(a_full, c, c + args.probe_chars + 200, K), K)
                    if rr > bestr:
                        bestr, bestc = rr, c
                if bestc >= 0:
                    first_pos = bestc
                    break
        if first_pos < 0:
            continue
        win = min(len(txt), args.probe_chars + 400)
        a_win = a_full[first_pos:first_pos + win + 200]
        l_win = a_lab[first_pos:first_pos + len(a_win)]
        y, mig = migrate(txt[:win], a_win, l_win)
        all_chars.append(txt[:win])
        all_y.append(y.tolist())
        mig_total += mig

    chars = "".join(all_chars)
    ys = np.array(all_y, dtype=np.int64) if all_y else np.zeros(0, dtype=np.int64)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, chars=np.array(chars, dtype=object), y=ys)
    print("\nTier C：%d 字符，可对齐 %d (%.1f%%)，迁移标点 %d"
          % (len(chars), int((ys >= 0).sum()),
             100.0 * (ys >= 0).mean() if len(ys) else 0, mig_total))
    print("  -> %s" % args.out)


def _slice_index(text, lo, hi, K):
    idx = {}
    for i in range(max(0, lo), min(len(text) - K + 1, hi)):
        idx.setdefault(text[i:i + K], i)
    return idx


def migrate(b_txt, a_txt, a_lab):
    """在已定位的窗口内做字符级 DP，迁移标点。"""
    from migrate_punct import align_segment
    y = np.full(len(b_txt), -100, dtype=np.int64)
    ops = align_segment(a_txt[:len(b_txt)], b_txt)
    mig = 0
    for ai, bj, op in ops:
        if op != "m":
            continue
        lab = a_lab[ai] if ai < len(a_lab) else 0
        if lab > 0:
            y[bj] = lab
            mig += 1
    return y, mig


if __name__ == "__main__":
    main()
