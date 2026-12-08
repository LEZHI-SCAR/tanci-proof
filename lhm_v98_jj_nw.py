# -*- coding: utf-8 -*-
"""《榴花梦》1998 版 vs 晋江版：带 indel 的逐字比对（Needleman-Wunsch）。

前面用「锚点 + 线性插值」的做法有个致命缺陷：实测失配率 130%~258%，
说明两版之间存在**插入/删除**（indel），不是零星替换。线性插值会把
 indel 摊成位移，导致标点比对全面错位（表现为「，-> 。」占 48%）。

本脚本改用真正的序列比对：
  - Needleman-Wunsch 全局比对（a=1998 版卷, b=晋江版卷）
  - 比对后得到「a 下标 -> b 下标」的映射，以及 indel 统计
  - 只有在**字符相同**的对齐格上才比较标点（这是可靠的）
  - indel 位置单独统计（那正是 1998 版 OCR 丢字/多字的地方）

为控制 O(n*m) 的代价，对每卷先做锚点分段，只在锚点界定的
「同长度小段」上做精确 DP；跨段的长 indel 用「长度差」统计。

输出：work/lhm_v98_jj_align_detail.json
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
    d = os.path.join(NEWBOOK, "榴花梦晋江版")
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "*.txt")), key=_num):
        b = os.path.basename(p)
        m = re.search(r"第([一二三四五六七八九十百零]+)卷", b)
        if not m:
            continue
        t = s2t(read(p))
        out[cn2int(m.group(1))] = "".join(
            c for c in t if RE_HAN.match(c) or RE_PUNCT.match(c))
    return out


def punct_positions(text):
    """-> (标点字典{汉字下标:标点}, 纯汉字串)"""
    pos, cur = {}, []
    for c in text:
        if RE_HAN.match(c):
            cur.append(c)
        elif RE_PUNCT.match(c) and cur:
            pos[len(cur) - 1] = c
    return pos, "".join(cur)


def nw_align(a, b, match=2, mismatch=-1, gap=-1):
    """全局比对。返回 [(ai, bi, op)]，op in {'M'(同),'X'(替换),'A'(a多),'B'(b多)}。

    用滚动数组 + traceback 矩阵。规模控制在 <=4000x4000。
    """
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return []
    NEG = -10 ** 9
    prev = [0] * (m + 1)
    for j in range(1, m + 1):
        prev[j] = prev[j - 1] + gap
    tb = bytearray((n + 1) * (m + 1))     # 0=diag 1=up(a多) 2=left(b多)
    for j in range(1, m + 1):
        tb[j] = 2
    for i in range(1, n + 1):
        cur = [prev[0] + gap] + [0] * m
        tb[i * (m + 1)] = 1
        ai = a[i - 1]
        for j in range(1, m + 1):
            d = prev[j - 1] + (match if ai == b[j - 1] else mismatch)
            u = prev[j] + gap
            l = cur[j - 1] + gap
            best = d
            op = 0
            if u > best:
                best, op = u, 1
            if l > best:
                best, op = l, 2
            cur[j] = best
            tb[i * (m + 1) + j] = op
        prev = cur
    # traceback
    out = []
    i, j = n, m
    while i > 0 or j > 0:
        op = tb[i * (m + 1) + j] if (i > 0 and j > 0) else (1 if i > 0 else 2)
        if op == 0:
            out.append((i - 1, j - 1, "M" if a[i - 1] == b[j - 1] else "X"))
            i -= 1; j -= 1
        elif op == 1:
            out.append((i - 1, -1, "A"))
            i -= 1
        else:
            out.append((-1, j - 1, "B"))
            j -= 1
    out.reverse()
    return out


def anchors_of(a, b, K=8):
    idx = collections.defaultdict(list)
    for i in range(len(b) - K + 1):
        idx[b[i:i + K]].append(i)
    raw = []
    i = 0
    while i + K <= len(a):
        c = idx.get(a[i:i + K])
        if c:
            for j in c:
                raw.append((i, j))
        i += 1
    if not raw:
        return []
    raw.sort()
    n = len(raw)
    tails, ti = [], []
    par = [-1] * n
    for k in range(n):
        v = raw[k][1]
        p = bisect.bisect_left(tails, v)
        if p == len(tails):
            tails.append(v); ti.append(k); par[k] = -1 if p == 0 else ti[p - 1]
        else:
            tails[p] = v; ti[p] = k; par[k] = -1 if p == 0 else ti[p - 1]
    if not ti:
        return []
    k = ti[-1]
    seq = []
    while k != -1:
        seq.append(raw[k]); k = par[k]
    seq.reverse()
    return seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=3000,
                    help="每卷做 NW 的最大字符窗口")
    ap.add_argument("--out", default=os.path.join(BASE, "work", "lhm_v98_jj_align_detail.json"))
    args = ap.parse_args()

    jj = load_jj()
    vdir = os.path.join(BASE, "work", "lhm_v98_vols")

    stats = collections.Counter()
    conf = collections.Counter()
    per_vol = []
    diff_samples = []

    for vp in sorted(glob.glob(os.path.join(vdir, "v*.txt"))):
        vol = int(os.path.basename(vp)[1:4])
        if vol not in jj:
            continue
        a_pos, a_han = punct_positions(s2t(read(vp)))
        b_pos, b_han = punct_positions(jj[vol])

        anc = anchors_of(a_han, b_han)
        if len(anc) < 3:
            continue

        # 按锚点切段，每段独立 NW（长度相近，DP 可控）
        v_stats = collections.Counter()
        for k in range(len(anc) - 1):
            ai, bi = anc[k]
            ai2, bi2 = anc[k + 1]
            da, db = ai2 - ai, bi2 - bi
            if da <= 0 or db <= 0:
                continue
            if da > args.window:
                # 段太长：按固定步长滑动比较
                step = args.window // 2
                for st in range(0, da - step, step):
                    sub_a = a_han[ai + st:ai + st + step]
                    sub_b = b_han[bi + st:bi + st + step]
                    if len(sub_a) != len(sub_b):
                        continue
                    for t in range(len(sub_a)):
                        if sub_a[t] != sub_b[t]:
                            v_stats["sub_char_mismatch"] += 1
                            break
                continue
            ops = nw_align(a_han[ai:ai2], b_han[bi:bi2])
            for (xa, xb, op) in ops:
                if op == "M":
                    v_stats["match"] += 1
                    pa = a_pos.get(ai + xa)
                    pb = b_pos.get(bi + xb)
                    if pa and pb:
                        if pa == pb:
                            v_stats["punct_same"] += 1
                        else:
                            v_stats["punct_diff"] += 1
                            conf[(pa, pb)] += 1
                            if len(diff_samples) < 600:
                                diff_samples.append({
                                    "vol": vol,
                                    "a": pa, "b": pb,
                                    "ctx_a": a_han[max(0, ai + xa - 16):ai + xa + 16],
                                    "ctx_b": b_han[max(0, bi + xb - 16):bi + xb + 16]})
                    elif pa:
                        v_stats["only_a"] += 1
                        conf[(pa, "-")] += 1
                    elif pb:
                        v_stats["only_b"] += 1
                        conf[("-", pb)] += 1
                elif op == "X":
                    v_stats["sub"] += 1
                elif op == "A":
                    v_stats["del"] += 1     # a 有 b 无（1998 多字 / 晋江缺字）
                else:
                    v_stats["ins"] += 1     # b 有 a 无
        stats.update(v_stats)
        per_vol.append({"vol": vol, **dict(v_stats)})
        if len(per_vol) % 20 == 0:
            print("  已处理 %d 卷" % len(per_vol))

    print("\n=== 全书比对统计 ===")
    for k in ("match", "sub", "del", "ins", "punct_same", "punct_diff",
              "only_a", "only_b", "sub_char_mismatch"):
        print("  %-16s %d" % (k, stats[k]))
    tot_char = stats["match"] + stats["sub"]
    if tot_char:
        print("  字符一致率 %.4f  (match/总比对列)" % (stats["match"] / tot_char))
    pb = stats["punct_same"] + stats["punct_diff"]
    if pb:
        print("  两版同位标点一致率 %.4f (%d/%d)"
              % (stats["punct_same"] / pb, stats["punct_same"], pb))

    print("\n=== 标点混淆矩阵 (1998 -> 晋江) ===")
    for (a, b), n in conf.most_common(20):
        print("  %-3s -> %-3s : %6d" % (a, b, n))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"stats": dict(stats),
                   "confusion": {"%s->%s" % k: v for k, v in conf.items()},
                   "per_vol": per_vol,
                   "samples": diff_samples},
                  f, ensure_ascii=False, indent=1)
    print("\n-> %s" % args.out)


if __name__ == "__main__":
    main()
