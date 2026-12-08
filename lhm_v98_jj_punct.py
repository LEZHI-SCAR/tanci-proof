# -*- coding: utf-8 -*-
"""《榴花梦》1998 版 360 卷 vs 晋江版 126 卷：卷内逐字对齐 + 标点互校。

本脚本建立在两个已实测确认的事实之上：

  事实1（v5）：1998 版十册可切成 **360 个正卷**，卷号 1~360 无缺无重，
        正文汉字 476.96 万。
  事实2（本轮实测）：**同号卷之间是天然对应**。
        卷50: 晋江 15156 字 vs 1998 15010 字（比 0.990），多重集交集 0.9909
        卷100: 晋江 13475 vs 1998 13328（比 0.989），交集 0.9905
        卷126: 晋江 13476 vs 1998 12068（比 0.896），交集 0.9834
        卷1/2 因含卷首楔子，长度比偏低（0.78/0.68）但交集仍 0.90/0.98。

  之前的「卷级映射只命中 43.3%」是**锚点法失效**造成的假象：
        K-gram 锚点会被散布型 OCR 错误打断（实测连续 4 字完全正确率
        仅 16.8%），所以严格锚点在后段全灭；而字符多重集却几乎完全一致。

对齐算法（对每卷独立做）：
  1. 种子定位：在晋江卷文本中找所有「与 1998 卷某 8 字窗口完全相同」的
     位置，得到候选锚点集合。
  2. 单调链：用「最长单调锚点链」（DP，类似 LCS 但用锚点稀疏化）
     求出锚点到锚点的对应。
  3. 区间插值：相邻锚点之间按字符数线性对齐，产出 1998 位置 -> 晋江位置
     的映射表（仅覆盖有锚点的区间）。
  4. 标点互校：在映射区间上比较「1998 印刷标点位置」与「晋江人工标点位置」，
     产出 相同 / 仅A / 仅B 三类差异。

输出：work/lhm_v98_jj_punct_diff.json
"""
import os
import re
import glob
import sys
import json
import argparse
import bisect
import collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"

RE_HAN = re.compile(r"[一-鿿]")
RE_PUNCT = re.compile(r"[，。！？；：、]")

try:
    import opencc
    CC = opencc.OpenCC("s2t")
except Exception:
    CC = None


def read(p):
    return open(p, encoding="utf-8", errors="ignore").read()


def _num(p):
    m = re.match(r"(\d+)", os.path.basename(p))
    return int(m.group(1)) if m else 9999


def s2t(s):
    return CC.convert(s) if CC else s


def han(s):
    return "".join(c for c in s if RE_HAN.match(c))


D = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
     "六": 6, "七": 7, "八": 8, "九": 9}


def cn2int(s):
    if s == "十":
        return 10
    if "百" in s:
        a, b = s.split("百")
        return (D.get(a, 1) if a else 1) * 100 + (cn2int(b) if b else 0)
    if "十" in s:
        a, b = s.split("十")
        return (D.get(a, 1) if a else 1) * 10 + (D.get(b, 0) if b else 0)
    v = 0
    for c in s:
        v = v * 10 + D.get(c, 0)
    return v


def load_jj():
    """-> {卷号: (纯文本含标点, 纯汉字)}"""
    d = os.path.join(NEWBOOK, "榴花梦晋江版")
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "*.txt")), key=_num):
        b = os.path.basename(p)
        m = re.search(r"第([一二三四五六七八九十百零]+)卷", b)
        if not m:
            continue
        t = s2t(read(p))
        full = "".join(c for c in t if RE_HAN.match(c) or RE_PUNCT.match(c))
        out[cn2int(m.group(1))] = full
    return out


def punct_positions(text):
    """-> {汉字下标: 标点}，标点挂在前一个汉字上（与训练标签一致）。"""
    pos, hp, cur = {}, [], []
    for c in text:
        if RE_HAN.match(c):
            hp.append(len(cur))
            cur.append(c)
        elif RE_PUNCT.match(c) and cur:
            pos[len(cur) - 1] = c
    return pos, "".join(cur)


def align_vol(a_han, b_han, K=8, max_anchor=200000):
    """在 b_han 中找 a_han 的锚点，返回 [(a_pos, b_pos)] 单调递增的**最长子序列**。

    关键：散布型 OCR 错误会让部分锚点「错位」（a 里的字被认错，
    导致同一个 8 字串在 b 中出现在多个位置）。必须用**最长单调子序列**
    (LIS) 而不是贪心，否则会被错位锚点带偏。
    """
    if len(a_han) < K or len(b_han) < K:
        return []
    idx = collections.defaultdict(list)
    for i in range(len(b_han) - K + 1):
        idx[b_han[i:i + K]].append(i)

    # 在 a 中滑窗找锚点
    raw = []
    i = 0
    while i + K <= len(a_han):
        g = a_han[i:i + K]
        cands = idx.get(g)
        if cands:
            for j in cands:
                raw.append((i, j))
                if len(raw) >= max_anchor:
                    break
            if len(raw) >= max_anchor:
                break
        i += 1
    if not raw:
        return []

    # --- LIS：按 a 升序、b 升序排序后取 b 的严格递增最长子序列 ---
    raw.sort()
    n = len(raw)
    # tails[k] = 长度 k+1 的子序列的最小末值
    tails = []
    tails_idx = []
    par = [-1] * n
    for k in range(n):
        v = raw[k][1]
        p = bisect.bisect_left(tails, v)
        if p == len(tails):
            tails.append(v)
            tails_idx.append(k)
            par[k] = -1 if p == 0 else tails_idx[p - 1]
        else:
            tails[p] = v
            tails_idx[p] = k
            par[k] = -1 if p == 0 else tails_idx[p - 1]
    if not tails_idx:
        return []
    k = tails_idx[-1]
    seq = []
    while k != -1:
        seq.append(raw[k])
        k = par[k]
    seq.reverse()
    return seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-vols", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(BASE, "work", "lhm_v98_jj_punct_diff.json"))
    args = ap.parse_args()

    jj = load_jj()
    print("晋江版 %d 卷" % len(jj))

    vdir = os.path.join(BASE, "work", "lhm_v98_vols")
    vfiles = sorted(glob.glob(os.path.join(vdir, "v*.txt")))

    rows = []
    for vp in vfiles:
        vol = int(os.path.basename(vp)[1:4])
        if vol not in jj:
            continue
        # 1998 版：含标点 -> 标点位置 + 纯汉字
        a_full = s2t(read(vp))
        a_pos, a_han = punct_positions(a_full)
        b_full = jj[vol]
        b_pos, b_han = punct_positions(b_full)

        anchors = align_vol(a_han, b_han)
        if len(anchors) < 3:
            rows.append({"vol": vol, "anchors": len(anchors), "aligned": 0,
                         "a_chars": len(a_han), "b_chars": len(b_han)})
            continue

        # 锚点覆盖的 a 区间
        a0, b0 = anchors[0]
        a1, b1 = anchors[-1]
        # 建 a->b 映射（分段线性）
        segs = []
        for k in range(len(anchors) - 1):
            ai, bi = anchors[k]
            ai2, bi2 = anchors[k + 1]
            if ai2 > ai:
                segs.append((ai, ai2, bi, bi2))

        # 统计对齐字符数与标点
        aligned_chars = 0
        both = same = only_a = only_b = 0
        diffs = []
        for ai, ai2, bi, bi2 in segs:
            if ai2 - ai <= 0 or bi2 - bi <= 0:
                continue
            aligned_chars += ai2 - ai
            # 逐字比较标点
            for t in range(ai2 - ai):
                pa = a_pos.get(ai + t)
                pb = b_pos.get(bi + t)
                if pa and pb:
                    both += 1
                    if pa == pb:
                        same += 1
                    else:
                        diffs.append({"vol": vol, "a_off": ai + t, "b_off": bi + t,
                                      "a": pa, "b": pb})
                elif pa:
                    only_a += 1
                    diffs.append({"vol": vol, "a_off": ai + t, "b_off": bi + t,
                                  "a": pa, "b": None})
                elif pb:
                    only_b += 1
                    diffs.append({"vol": vol, "a_off": ai + t, "b_off": bi + t,
                                  "a": None, "b": pb})
        rows.append({"vol": vol, "anchors": len(anchors),
                     "aligned": aligned_chars,
                     "a_chars": len(a_han), "b_chars": len(b_han),
                     "cover_a": aligned_chars / max(1, len(a_han)),
                     "both": both, "same": same,
                     "only_a": only_a, "only_b": only_b,
                     "same_rate": same / max(1, both) if both else 0})
        if len(rows) % 20 == 0:
            print("  已处理 %d 卷" % len(rows))

    good = [r for r in rows if r.get("aligned", 0) > 0]
    print("\n成功对齐 %d / %d 卷" % (len(good), len(rows)))
    ta = sum(r["aligned"] for r in good)
    tb = sum(r["a_chars"] for r in good)
    print("对齐字符 %d / 1998版该卷总字 %d (%.1f%%)" % (ta, tb, ta * 100.0 / max(1, tb)))
    sb = sum(r["both"] for r in good)
    ss = sum(r["same"] for r in good)
    oa = sum(r["only_a"] for r in good)
    ob = sum(r["only_b"] for r in good)
    print("两版都有标点的位置 %d，其中标点相同 %d (%.2f%%)" % (sb, ss, ss * 100.0 / max(1, sb)))
    print("仅 1998 版有 %d，仅晋江版有 %d" % (oa, ob))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"rows": rows}, f, ensure_ascii=False, indent=1)
    print("-> %s" % args.out)


if __name__ == "__main__":
    main()
