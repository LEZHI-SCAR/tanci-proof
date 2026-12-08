# -*- coding: utf-8 -*-
"""**探针：v<0 的 31,725 行（非序）为什么匹配不上？（E-4i 续④）**

════════════════════════════════════════════════════════════════════
已查明
════════════════════════════════════════════════════════════════════
· 「无 ri」10,377 列 = **正常过滤**（附册 4,257 + 汉字<3 短行 6,120）
  ⇒ **不是对齐表的锅**，上一轮落点假设被推翻。
· 「v<0」32,739 行 = 主因；其中序区只占 1,014 行，
  **31,725 行散布全书 5,824 页** ⇒ 真正的算法损失。
· 单调化主动丢 **2,250 行**（DP 中位 conf 0.7143 = 全书中位 ⇒
  **不是低质量匹配被剔除**，而是顺序冲突）。
· 1998 侧**富余 165,027 条韵句**未被占用（24%）⇒ **不是候选不够**。

════════════════════════════════════════════════════════════════════
本脚本回答：这些行的「最佳可能匹配」有多好？
════════════════════════════════════════════════════════════════════
`dp_align` 是**全局单路径 DP**：一行匹配不上就整行跳过（gapr 惩罚）。
所以「v<0」= **在全局单调约束下没有找到可接受的匹配**。

对每条 v<0 行，我们在**局部窗口**内找它与 1998 韵句的**最佳 LCS 相似度**：
  · 若最佳相似度**很高**（≈1.0）⇒ 只是被全局顺序卡住
    ⇒ 解法是**局部重定位 / 二次对齐**，不是放宽判据；
  · 若最佳相似度**很低**（≈0.3）⇒ 真的是内容对不上
    ⇒ 多半是 **OCR 残缺行**（缺字太多）或 **散文行**（无对应韵句）
    ⇒ 解法是补字/散文处理，**对齐无解**。

⇒ 这是「**该往哪个方向投工程量**」的决定性判据。
"""
import os
import re
import sys
import json
import time
import argparse
import collections

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
ALIGN_DIR = os.path.join(BASE, "work", "lhm_align_page")
BASE3 = os.path.join(BASE, "work", "lhm_teng_base3.json")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


def lcs_len(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0] * (len(b) + 1)
        for j, cb in enumerate(b, 1):
            if ca == cb:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = cur[j - 1] if cur[j - 1] >= prev[j] else prev[j]
        prev = cur
    return prev[-1]


def sim(a, b):
    if not a or not b:
        return 0.0
    return lcs_len(a, b) / float(min(len(a), len(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=3000,
                    help="抽多少条 v<0 行做最佳相似度分析")
    ap.add_argument("--window", type=int, default=60,
                    help="局部搜索窗口（韵句条数）")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()

    from lhm_v98_marked import load_v98_verses_marked

    verses = load_v98_verses_marked(verbose=True)
    vtext = ["".join(HAN.findall(v[1])) for v in verses]

    d = json.load(open(BASE3, encoding="utf-8"))
    pages = d["pages"]
    z = np.load(os.path.join(ALIGN_DIR, "line_map12mr.npz"), allow_pickle=True)
    r2v = z["row2v"]
    rm = z["rowmeta"]
    v2row = z["v2row"]

    # 序区（卷一前 60 页）
    seq_pis = set(range(0, 60))

    vneg = [ri for ri in range(len(r2v)) if int(r2v[ri]) < 0]
    nonseq = [ri for ri in vneg
              if int(rm[ri][0]) not in seq_pis]
    print("  v<0 总 %d   非序 %d" % (len(vneg), len(nonseq)))

    # 抽样
    step = max(1, len(nonseq) // a.sample)
    sample = nonseq[::step][:a.sample]
    print("  抽样 %d 条做局部最佳相似度分析" % len(sample))

    buckets = collections.Counter()
    by_len = collections.defaultdict(list)
    samples_best = []
    t_prev = t0
    for n, ri in enumerate(sample):
        pi, li = int(rm[ri][0]), int(rm[ri][1])
        txt = "".join(HAN.findall(pages[pi]["u"][li]))
        if not txt:
            continue
        # 局部窗口：以左右邻居已对齐的韵句号为界
        lo, hi = 0, len(vtext) - 1
        for j in range(ri - 1, -1, -1):
            if int(r2v[j]) >= 0:
                lo = int(r2v[j])
                break
        for j in range(ri + 1, len(r2v)):
            if int(r2v[j]) >= 0:
                hi = int(r2v[j])
                break
        lo = max(0, lo - a.window)
        hi = min(len(vtext) - 1, hi + a.window)
        best = 0.0
        best_v = -1
        for v in range(lo, hi + 1):
            s = sim(txt, vtext[v])
            if s > best:
                best = s
                best_v = v
        if best >= 0.999:
            buckets["≈1.0 完全匹配(被顺序卡住)"] += 1
        elif best >= 0.85:
            buckets["0.85~1.0 高度相似"] += 1
        elif best >= 0.60:
            buckets["0.60~0.85 中等相似"] += 1
        elif best >= 0.35:
            buckets["0.35~0.60 低相似"] += 1
        else:
            buckets["<0.35 基本对不上"] += 1
        by_len[len(txt)].append(best)
        if len(samples_best) < 10 and best >= 0.999:
            samples_best.append((pi, li, txt[:24], best, best_v))
        if (n + 1) % 500 == 0:
            el = time.time() - t0
            print("    %d/%d  用时 %.0fs  预计剩余 %.0fs"
                  % (n + 1, len(sample), el,
                     el / (n + 1) * (len(sample) - n - 1)), flush=True)

    print()
    print("  ★ 局部最佳相似度分布（v<0 非序行）：")
    tot = sum(buckets.values())
    for k, v in sorted(buckets.items(), key=lambda x: -x[1]):
        print("    %-28s %5d  %5.1f%%" % (k, v, 100.0 * v / max(1, tot)))

    # 按文本长度分组的最佳相似度
    print()
    print("  按文本长度的最佳相似度中位：")
    for L in sorted(by_len):
        vals = sorted(by_len[L])
        if len(vals) >= 5:
            print("    %2d 字：n=%-5d 中位 %.3f  ≥0.85 占比 %.1f%%"
                  % (L, len(vals), vals[len(vals) // 2],
                     100.0 * sum(1 for x in vals if x >= 0.85) / len(vals)))

    if samples_best:
        print()
        print("  「完全匹配却被跳过」的样例：")
        for s in samples_best:
            print("    page=%d line=%d  %s  best=%.3f v=%d" % s)

    res = {"n_vneg": len(vneg), "n_nonseq": len(nonseq),
           "sample": len(sample), "buckets": dict(buckets),
           "by_len": {str(L): {"n": len(v),
                               "median": sorted(v)[len(v) // 2],
                               "pct_ge_085": round(
                                   100.0 * sum(1 for x in v if x >= 0.85)
                                   / len(v), 1)}
                      for L, v in sorted(by_len.items()) if len(v) >= 5},
           "samples_best": samples_best}
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print("\n-> %s" % a.out)
    print("耗时 %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
