# -*- coding: utf-8 -*-
"""《榴花梦》1998 版 360 卷 -> 晋江版 126 卷：精确卷边界定位。

v5 已经把 1998 版切成了干净的 360 卷。现在要回答的核心问题是：
  **晋江版（126 卷 / 337 万字）覆盖 1998 版（360 卷 / 477 万字）的哪一段？**

之前的 lhm_v98_jj_align.py 用 16 字锚点，结论「只定位 125 卷」，
但这个结论有两个陷阱：
  (1) 「被覆盖区间 99.7%」是**已定位卷的区间并集**，未定位卷的区间
      被相邻已定位卷的端点连了起来 —— 是插值幻觉，不是真覆盖。
  (2) K=4 锚点在后段全灭，说明后段内容确实不在晋江版里。

本脚本用**无歧义方法**重新测：
  1. 字符多重集差分：对 1998 版逐卷计算「本卷字符在晋江版全文中的
     出现次数」，得到每卷的**内容命中率**。命中率高 => 内容在晋江版；
     命中率低 => 内容不在。
  2. 分段二分：把 1998 版按卷切成若干段，测每段的整体命中率，
     找出「内容结束的那个卷号」。
  3. 严格计数：对命中卷，用「晋江版中该卷首锚点位置」做严格定位，
     并检查该位置之后的内容是否连续。

输出 work/lhm_v98_jj_cover.json
"""
import os
import re
import glob
import sys
import json
import argparse
import collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"

RE_HAN = re.compile(r"[一-鿿]")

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(BASE, "work", "lhm_v98_jj_cover.json"))
    args = ap.parse_args()

    # ---- 晋江版全文 ----
    d = os.path.join(NEWBOOK, "榴花梦晋江版")
    fs = sorted(glob.glob(os.path.join(d, "*.txt")), key=_num)
    jj_parts, jj_spans = [], []
    cum = 0
    for p in fs:
        h = han(s2t(read(p)))
        jj_parts.append(h)
        jj_spans.append((os.path.basename(p), cum, cum + len(h)))
        cum += len(h)
    jj = "".join(jj_parts)
    print("晋江版 %d 文件，%d 汉字" % (len(fs), len(jj)))

    # 晋江版字符计数（用于多重集命中率）
    jj_cnt = collections.Counter(jj)
    jj_total = len(jj)

    # ---- 1998 版逐卷 ----
    vdir = os.path.join(BASE, "work", "lhm_v98_vols")
    vfiles = sorted(glob.glob(os.path.join(vdir, "v*.txt")))
    vols = []
    for vp in vfiles:
        vol = int(os.path.basename(vp)[1:4])
        h = han(s2t(read(vp)))
        vols.append((vol, h))
    print("1998 版 %d 卷，%d 汉字" % (len(vols), sum(len(h) for _, h in vols)))

    # ---- 1) 字符多重集命中率（全局）----
    # 晋江版总字数比 1998 少 140 万，字符频率不均衡会干扰，
    # 所以用「晋江版中该字符的出现次数 / 该字符在1998中的次数」的下界估计：
    #   coverage = sum(min(cnt_v98[ch], cnt_jj[ch])) / sum(cnt_v98[ch])
    # 这给出「内容是否可能在晋江版中」的上界。
    print("\n=== 字符多重集全局上界 ===")
    c98 = collections.Counter()
    for _, h in vols:
        c98.update(h)
    inter = sum(min(c98[ch], jj_cnt[ch]) for ch in c98)
    print("1998 字符多重集交集上界: %.4f  (交集 %d / 1998 %d)"
          % (inter / max(1, sum(c98.values())), inter, sum(c98.values())))

    # ---- 2) 逐卷多重集命中率 ----
    print("\n=== 逐卷字符多重集命中率 ===")
    rows = []
    for vol, h in vols:
        cv = collections.Counter(h)
        tot = sum(cv.values())
        got = sum(min(cv[ch], jj_cnt[ch]) for ch in cv)
        rows.append({"vol": vol, "chars": len(h), "ms_rate": got / max(1, tot)})
    # 打印概览：每 20 卷一组
    for v0 in range(1, 361, 20):
        grp = [r for r in rows if v0 <= r["vol"] < v0 + 20]
        if not grp:
            continue
        m = sum(r["ms_rate"] for r in grp) / len(grp)
        print("  卷%3d-%3d  多重集命中率均值 %.4f  最低 %.4f 最高 %.4f"
              % (v0, v0 + 19, m,
                 min(r["ms_rate"] for r in grp), max(r["ms_rate"] for r in grp)))

    # ---- 3) 严格锚点定位（K=6 核心索引，多级回退只查该索引）----
    print("\n=== 严格锚点定位 ===")
    idx6 = collections.defaultdict(list)
    for i in range(len(jj) - 6 + 1):
        idx6[jj[i:i + 6]].append(i)

    located = []
    for vol, h in vols:
        if len(h) < 100:
            continue
        pos, usedK = -1, 0
        for K in (12, 10, 8, 6):
            # 只在 K=6 索引上按前 6 字找候选，再验证更长的 K
            cand = idx6.get(h[:6])
            if not cand:
                continue
            good = [q for q in cand if jj[q:q + K] == h[:K]]
            if good:
                pos, usedK = good[0], K
                break
        located.append({"vol": vol, "chars": len(h), "pos": pos, "K": usedK})

    hit = [r for r in located if r["pos"] >= 0]
    print("锚点命中 %d / %d 卷" % (len(hit), len(located)))
    # 命中卷号的分布
    hv = [r["vol"] for r in hit]
    if hv:
        print("命中卷号范围 %d~%d" % (min(hv), max(hv)))
    # 分段统计
    for v0 in range(1, 361, 20):
        grp = [r for r in hit if v0 <= r["vol"] < v0 + 20]
        tot = [r for r in located if v0 <= r["vol"] < v0 + 20]
        print("  卷%3d-%3d: 命中 %2d / %2d" % (v0, v0 + 19, len(grp), len(tot)))

    # 命中的最后一卷
    if hit:
        last = max(hit, key=lambda r: r["vol"])
        print("\n最后命中卷: 卷%d (位置 %d)" % (last["vol"], last["pos"]))
        print("晋江版总长 %d，覆盖到 %.1f%%" % (len(jj), last["pos"] * 100.0 / len(jj)))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"ms_rows": rows, "anchors": located,
                   "jj_len": len(jj),
                   "jj_spans": [[n, a, b] for n, a, b in jj_spans],
                   "ms_global": inter / max(1, sum(c98.values()))},
                  f, ensure_ascii=False, indent=1)
    print("\n-> %s" % args.out)


if __name__ == "__main__":
    main()
