# -*- coding: utf-8 -*-
"""DP 对齐成果验收（verify_lhm_align_dp.py）。

五项验收：
  ① 覆盖率：命中行占比 / 认领韵句占比
  ② 分数分布：匹配对相似度的 p10/p50/p90（低分尾部 = 误配风险）
  ③ 单调性：row2v 在已对齐行上必须非递减；册级首尾韵句必须递增
  ④ **独立真值**：178 册 84 页的窗口必须落在 V675570 附近
     （真值来自「行 ↔ 韵句 1:1」的人工推导，见交接手册 §3.10，与本对齐器无关）
  ⑤ 串列统计：多少行是「一行挤两个韵句」
"""
import os
import re
import sys
import json
import argparse
import collections

import numpy as np
import opencc

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_line import load_v98_verses
from lhm_align_dp import load_rows

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_page")
HAN = re.compile(r"[\u3400-\u9fff]")
_t2s = opencc.OpenCC("t2s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base3.json"))
    ap.add_argument("--align", default=os.path.join(OUTDIR, "line_map8.npz"))
    ap.add_argument("--report", default=os.path.join(BASE, "logs", "lhm_align_dp_verify.json"))
    ap.add_argument("--sample", type=int, default=30)
    a = ap.parse_args()

    verses = load_v98_verses(verbose=True)
    vtexts = [v[1] for v in verses]
    d = json.load(open(a.base, encoding="utf-8"))
    pages = d["pages"]
    rows = load_rows(pages)
    z = np.load(a.align)
    row2v = z["row2v"]
    v2row = z["v2row"]
    vconf = z["vconf"]
    M = len(rows)
    n_v = len(vtexts)
    out = {}

    # ---- ① 覆盖率 ----
    hit = row2v >= 0
    print("=== ① 覆盖率 ===")
    print("  正文行 %d，命中 %d（%.2f%%）" % (M, int(hit.sum()), 100.0 * hit.sum() / M))
    print("  1998 韵句 %d，认领 %d（%.2f%%）" % (n_v, int((v2row >= 0).sum()),
                                          100.0 * (v2row >= 0).sum() / n_v))
    out["rows"] = M
    out["hit"] = int(hit.sum())
    out["hit_rate"] = round(100.0 * hit.sum() / M, 4)
    out["verses"] = n_v
    out["claimed"] = int((v2row >= 0).sum())
    out["claimed_rate"] = round(100.0 * (v2row >= 0).sum() / n_v, 4)

    # ---- ② 分数分布 ----
    print("\n=== ② 匹配对相似度分布 ===")
    c = vconf[hit]
    for p in (1, 5, 10, 25, 50, 75, 90, 99):
        print("  p%-3d %.3f" % (p, np.percentile(c, p)))
    out["p10"] = round(float(np.percentile(c, 10)), 4)
    out["p50"] = round(float(np.percentile(c, 50)), 4)
    out["p90"] = round(float(np.percentile(c, 90)), 4)
    lo = int((c < 0.34).sum())
    print("  分数 < 0.34 的匹配：%d（%.1f%%）—— 这些是误配风险区"
          % (lo, 100.0 * lo / max(1, len(c))))

    # ---- ③ 单调性 ----
    print("\n=== ③ 单调性 ===")
    seq = row2v[hit]
    dec = int((np.diff(seq) <= 0).sum())
    print("  已对齐行的韵句下标非递减：%s（逆序 %d 处）"
          % ("✓" if dec == 0 else "✗", dec))
    out["mono_violations"] = dec
    # 册级
    vol_rows = collections.OrderedDict()
    for i, (h, pi, li) in enumerate(rows):
        vol_rows.setdefault(pages[pi]["f"], []).append(i)
    chains = []
    for f, ris in vol_rows.items():
        vs = [int(row2v[r]) for r in ris if row2v[r] >= 0]
        if vs:
            chains.append((f, vs[0], vs[-1], len(vs)))
    bad = 0
    for i in range(1, len(chains)):
        if chains[i][1] <= chains[i - 1][2]:
            bad += 1
    print("  册级链：%d 册，首尾递增违例 %d 处" % (len(chains), bad))
    out["vol_chain_violations"] = bad
    gaps = np.diff([x[1] for x in chains])
    print("  相邻册首韵句间距：中位 %d，最小 %d，最大 %d"
          % (np.median(gaps), gaps.min(), gaps.max()))

    # ---- ④ 独立真值：178 册 84 页 ----
    print("\n=== ④ 独立真值：178 册 84 页 ===")
    gt = None
    for f, ris in vol_rows.items():
        m = re.match(r"^(\d+)_", f)
        if not m or m.group(1) != "178":
            continue
        # 找 178 册里页码 = 84 的页
        for pi, pg in enumerate(pages):
            if pg["f"] != f or pg["p"] != 84:
                continue
            vs = []
            for li, (t, k) in enumerate(zip(pg["u"], pg["k"])):
                if k != "t":
                    continue
                h = "".join(HAN.findall(t))
                if len(h) < 3:
                    continue
                ri = None
                for i, (hh, ppi, lli) in enumerate(rows):
                    if ppi == pi and lli == li:
                        ri = i
                        break
                if ri is None or row2v[ri] < 0:
                    continue
                vs.append((ri, int(row2v[ri]), h))
            if vs:
                print("  178 册 84 页：%d 个已对齐行" % len(vs))
                print("  行 %d -> V%d %s" % (vs[0][0], vs[0][1], vs[0][2]))
                print("  行 %d -> V%d %s" % (vs[-1][0], vs[-1][1], vs[-1][2]))
                print("  韵句区间 V%d..V%d（跨度 %d，对应 %d 行）"
                      % (vs[0][1], vs[-1][1], vs[-1][1] - vs[0][1] + 1, len(vs)))
                print("  ★ 真值 V675570 落在此区间内：%s"
                      % ("✓ 是" if vs[0][1] <= 675570 <= vs[-1][1] else "✗ 否"))
                gt = {"v_lo": vs[0][1], "v_hi": vs[-1][1], "rows": len(vs),
                      "hit_675570": bool(vs[0][1] <= 675570 <= vs[-1][1])}
                out["gt_178_p84"] = gt
    if gt is None:
        print("  ⚠ 未找到 178 册 84 页")

    # ---- ⑤ 串列统计 ----
    print("\n=== ⑤ 串列（一行挤多韵句）统计 ===")
    long_rows = 0
    aligned_long = 0
    for ri in range(M):
        L = len(rows[ri][0])
        if L > 7:
            long_rows += 1
            if row2v[ri] >= 0:
                aligned_long += 1
    print("  行长 >7 的行：%d（%.2f%%），其中已对齐 %d"
          % (long_rows, 100.0 * long_rows / M, aligned_long))
    out["long_rows"] = long_rows
    out["long_aligned"] = aligned_long

    # 未认领韵句的连续段长度（OCR 漏检的整列）
    un = np.where(v2row < 0)[0]
    runs = []
    if len(un):
        brk = np.where(np.diff(un) > 1)[0]
        starts = np.concatenate([[0], brk + 1])
        ends = np.concatenate([brk, [len(un) - 1]])
        runs = (ends - starts + 1)
    if len(runs):
        print("  未认领韵句 %d 段：长度中位 %d，最大 %d，单句段占 %.1f%%"
              % (len(runs), int(np.median(runs)), int(runs.max()),
                 100.0 * (runs == 1).mean()))
        out["unclaimed_runs"] = int(len(runs))
        out["unclaimed_run_median"] = int(np.median(runs))

    # ---- 抽样 ----
    if a.sample:
        print("\n=== 抽样（随机对齐对） ===")
        rng = np.random.default_rng(42)
        idx = np.where(hit)[0]
        pick = rng.choice(idx, size=min(a.sample, len(idx)), replace=False)
        for ri in sorted(pick):
            v = int(row2v[ri])
            print("  行%-7d %.2f | %-16s || %s"
                  % (ri, vconf[ri], rows[ri][0][:16], vtexts[v]))

    with open(a.report, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("\n-> %s" % a.report)


if __name__ == "__main__":
    main()
