# -*- coding: utf-8 -*-
"""**探针：「完全匹配却被跳过」的行到底被谁抢走了？（E-4i 续⑤）**

════════════════════════════════════════════════════════════════════
`probe_e24` 的关键结论
════════════════════════════════════════════════════════════════════
对 800 条 v<0（非序）行做**局部窗口最佳 LCS 相似度**分析：

| 最佳相似度 | 条数 | 占比 | 判读 |
|---|---|---|---|
| <0.35 基本对不上 | 379 | **47.4%** | OCR 残缺/散文 ⇒ **对齐无解**，只能补字 |
| 0.35~0.60 低相似 | 136 | 17.0% | 残缺较重 |
| 0.60~0.85 中等相似 | 184 | 23.0% | 部分可救 |
| 0.85~1.0 高度相似 | 55 | 6.9% | 接近可救 |
| **≈1.0 完全匹配却被跳过** | **46** | **5.8%** | ★ **被全局顺序卡住 ⇒ 可工程回收** |

⚠️ 但「≈1.0」有两种可能，必须分清：
  (a) 那条韵句 v **已被别的行占用**（一对一映射冲突）⇒ 抢占了；
  (b) 那条韵句 v **没人用**（1998 侧富余 165,027 条）⇒ 纯粹是 DP 路径没走它。
⇒ (a) 和 (b) 的解法完全不同，**必须查清**。

本脚本对「≈1.0」的样例逐一核对 `v2row[v]`：
  · v2row[v] == 该行自己 ⇒ 矛盾，说明是别的口径问题；
  · v2row[v] == 别的行 ri' ⇒ **被抢占**（一对一冲突）；
  · v2row[v] == -1 ⇒ **无人占用**，纯路径问题（可通过局部重定位救回）。

并统计**全书**中「有唯一完美匹配且该韵句未被占用」的 v<0 行数
⇒ 这才是**局部重定位能回收的上限**。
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
    ap.add_argument("--sample", type=int, default=1500)
    ap.add_argument("--window", type=int, default=60)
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
    seq_pis = set(range(0, 60))

    # 反查：韵句 v 被哪一行占用
    v_owner = {}
    for ri in range(len(r2v)):
        v = int(r2v[ri])
        if v >= 0:
            v_owner[v] = ri

    vneg = [ri for ri in range(len(r2v)) if int(r2v[ri]) < 0]
    nonseq = [ri for ri in vneg if int(rm[ri][0]) not in seq_pis]

    step = max(1, len(nonseq) // a.sample)
    sample = nonseq[::step][:a.sample]

    cls = collections.Counter()
    detail = []
    for ri in sample:
        pi, li = int(rm[ri][0]), int(rm[ri][1])
        txt = "".join(HAN.findall(pages[pi]["u"][li]))
        if not txt:
            continue
        lo, hi = 0, len(vtext) - 1
        for j in range(ri - 1, -1, -1):
            if int(r2v[j]) >= 0:
                lo = int(r2v[j]); break
        for j in range(ri + 1, len(r2v)):
            if int(r2v[j]) >= 0:
                hi = int(r2v[j]); break
        lo = max(0, lo - a.window); hi = min(len(vtext) - 1, hi + a.window)
        best = 0.0; best_v = -1
        for v in range(lo, hi + 1):
            s = sim(txt, vtext[v])
            if s > best:
                best = s; best_v = v
        if best < 0.999:
            cls["非完美匹配(不计入)"] += 1
            continue
        owner = int(v2row[best_v])
        if owner == ri:
            cls["完美匹配但v2row指回自己"] += 1
        elif owner >= 0:
            cls["★完美匹配但韵句已被别行抢占"] += 1
            if len(detail) < 8:
                detail.append(("抢占", pi, li, txt[:20], best_v, owner,
                               "".join(HAN.findall(
                                   pages[int(rm[owner][0])]["u"][int(rm[owner][1])]))[:20]))
        else:
            cls["★★完美匹配且韵句无人占用(可救)"] += 1
            if len(detail) < 8:
                detail.append(("可救", pi, li, txt[:20], best_v, -1, ""))

    print()
    print("  ★ 完美匹配行的归属拆解（抽样 %d 条）：" % len(sample))
    for k, v in sorted(cls.items(), key=lambda x: -x[1]):
        print("    %-36s %5d  %5.1f%%" % (k, v, 100.0 * v / max(1, len(sample))))
    if detail:
        print()
        print("  样例：")
        for x in detail:
            print("    [%s] page=%d line=%d 「%s」 v=%d 占用者=%d 「%s」" % x)

    # 全书估算：可救的比例
    perfect = cls["★★完美匹配且韵句无人占用(可救)"]
    stolen = cls["★完美匹配但韵句已被别行抢占"]
    p = (perfect + stolen)
    rate_perfect_free = perfect / max(1, p)
    print()
    print("  ⇒ 在「完美匹配」的 v<0 行中，韵句**无人占用**的比例：%.1f%%"
          % (100.0 * rate_perfect_free))
    n_perfect_est = p / max(1, len(sample)) * len(nonseq)
    n_free_est = n_perfect_est * rate_perfect_free
    print("  ⇒ 全书非序 v<0 行 %d 中，完美匹配约 %d 条"
          % (len(nonseq), round(n_perfect_est)))
    print("  ⇒ 其中**韵句无人占用**（局部重定位可直接回收）约 **%d 条**"
          % round(n_free_est))

    res = {"n_vneg": len(vneg), "n_nonseq": len(nonseq),
           "sample": len(sample), "cls": dict(cls),
           "n_perfect_est": round(n_perfect_est),
           "n_free_est": round(n_free_est),
           "detail": detail}
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print("\n-> %s" % a.out)
    print("耗时 %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
