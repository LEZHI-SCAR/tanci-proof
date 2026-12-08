# -*- coding: utf-8 -*-
"""诊断：《笔生花》候选召回为何仅 30%。

候选：在 run 内按 mod7 网格取点。
真值：每个 verse 段的末字下标。

若两者对不上，可能是：
  H1 相位推断错（run 内 verse 起始偏移不唯一）
  H2 run 切分错（散文/marker 切断或未切断 run 的规则不对）
  H3 格律本身不成立（笔生花行内 verse 不按 7 字等距排布）
"""
import os
import sys
from collections import Counter

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

import lhm_grid_cands as GC
from build_e2_grid_cands import build_bsh_segments

rows = build_bsh_segments()
print("行数 %d" % len(rows))

n_truth = n_hit = n_cand = 0
mod_hist = Counter()
offset_gap_hist = Counter()
examples = []

for f, ln, segments in rows:
    truth = GC.truth_ends(segments)
    cands, infos = GC.candidates_for_line(segments)
    n_truth += len(truth)
    n_cand += len(cands)
    hit = len(set(cands) & set(truth))
    n_hit += hit

    # 统计：run 内相邻 verse 末字的间距
    for _rs, vs in GC.split_runs(segments):
        ends = [o + n - 1 for o, n, _k in vs]
        for a, b in zip(ends[:-1], ends[1:]):
            offset_gap_hist[b - a] += 1
        for o, n, _k in vs:
            mod_hist[o % 7] += 1

    if hit < len(truth) and len(examples) < 4:
        examples.append((f, ln, segments, truth, cands, infos))

print("真值末字 %d  候选 %d  命中 %d  召回 %.2f%%  密度 %.3f"
      % (n_truth, n_cand, n_hit, 100.0 * n_hit / n_truth, n_cand / n_truth))
print("\nrun 内 verse 末字间距分布 top12:", dict(offset_gap_hist.most_common(12)))
print("verse 起始偏移 mod7 分布:", dict(sorted(mod_hist.items())))

for f, ln, segments, truth, cands, infos in examples:
    print("\n--- %s L%d ---" % (f, ln))
    print("  segs:")
    for s in segments[:14]:
        print("     ", s)
    print("  truth(末字):", truth[:10])
    print("  cands      :", cands[:10])
    print("  infos      :", infos)
