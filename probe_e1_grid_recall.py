# -*- coding: utf-8 -*-
"""步骤 E-1 探针：七字格律候选生成器的**召回上限**实测。

问题
----
步骤 E 要把 p10 从「逐 token 自由预测标点位置」改成
「先按七字格律生成候选韵句边界，再在候选上判定」。

这个范式成立的前提是：**格律候选能高召回地覆盖真值韵句边界**。
如果候选集里真值边界只占 30%，那判定头再强也没用。

本探针只做一件事：量化候选集的召回上限与候选密度。
**不做任何模型训练**。

相位（phase）问题
----------------
无标点的纯汉字流里，韵句边界出现在「行内偏移 mod 7 == r」的位上，
但 r 未知（可能因行首 marker、缺字占位、散文混排而偏移）。
本探针枚举 r ∈ {0..6}，取最优相位，算：
    召回率 = 被候选集覆盖的真值韵句边界 / 真值韵句边界总数
    候选密度 = 候选位置数 / 真值边界数
并与「理想相位（用真值反推）」对比，量化相位锚定的难度。

注意
----
⚠️ 用真值反推理想相位是**上限**，不是可实施方案；
   可实施方案必须只用「无标点字符流」可得的信号。
   本探针两者都报，以便区分「格律先验不成立」与「相位难锚定」。
"""
import os
import re
import sys
import json
import glob
from collections import Counter

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


def load_jj():
    """重跑步骤 A 的行内切分，记录每行 verse 的行内汉字起始偏移。"""
    import build_lhm_jj_verses as B

    files = sorted(
        f for f in glob.glob(os.path.join(B.SRC_DIR, "*.txt"))
        if B.FULLTEXT_MARK not in os.path.basename(f)
    )
    rows = []          # (file, line, [(offset, n_han, kind), ...])
    n_verse = 0
    for path in files:
        base = os.path.basename(path)
        raw_lines = open(path, encoding="utf-8").read().split("\n")
        fixed = [B.normalize_punct(l) for l in raw_lines]
        for ln, line in enumerate(fixed, 1):
            s = line.strip().lstrip("\ufeff")
            if not s:
                continue
            subs = B.split_subs(B.split_sentences(s))
            if B.is_title_line(subs, s):
                continue
            items = []
            offset = 0
            for core, tail in B.split_sentences(s):
                for kind, payload, own_tail in B.classify_segment(
                        core, tail, not items):
                    items.append((offset, payload["n_han"], kind))
                    offset += payload["n_han"]
                    if kind == "verse":
                        n_verse += 1
            if any(k == "verse" for _o, _n, k in items):
                rows.append((base, ln, items))
    return rows, n_verse


def main():
    rows, n_verse = load_jj()
    print("行数（有韵句）=%d  韵句数=%d" % (len(rows), n_verse))

    # ---- ① 行内 verse 起始偏移 mod 7 的分布（真值相位）----
    phase_hist = Counter()
    # ---- ② 每行的真值边界偏移集合 ----
    row_bounds = []          # 每行：真值 verse 起始偏移 list
    for _f, _ln, items in rows:
        vo = [o for o, _n, k in items if k == "verse"]
        row_bounds.append(vo)
        for o in vo:
            phase_hist[o % 7] += 1

    tot_b = sum(len(v) for v in row_bounds)
    print("\n【①】行内 verse 起始偏移 mod 7 分布（真值相位）")
    for r in range(7):
        print("   mod7=%d  %7d  %5.2f%%" %
              (r, phase_hist[r], 100.0 * phase_hist[r] / max(1, tot_b)))

    # ---- ③ 相位枚举：给定 r，候选 = {o : o mod 7 == r} ----
    print("\n【②】固定相位 r 的候选召回（候选集 = 行内偏移 mod7==r 的全部位置）")
    best_overall = []
    for r in range(7):
        hit = 0
        for vo in row_bounds:
            # 该行内 offset mod 7 == r 的位置数
            if not vo:
                continue
            maxo = vo[-1]
            # 该行总长（含所有段）→ 用 verse 末偏移近似
            cand = set(range(r, maxo + 1, 7))
            hit += len(cand & set(vo))
        best_overall.append((hit, r))
    best_overall.sort(reverse=True)
    for hit, r in best_overall:
        print("   r=%d  命中 %7d / %7d  = %6.2f%%" %
              (r, hit, tot_b, 100.0 * hit / max(1, tot_b)))

    # ---- ④ 逐行最优相位（oracle）→ 上限 ----
    oracle_hit = 0
    oracle_cand = 0
    per_row_recall = Counter()
    for vo in row_bounds:
        if not vo:
            continue
        maxo = vo[-1]
        best = 0
        for r in range(7):
            cand = set(range(r, maxo + 1, 7))
            best = max(best, len(cand & set(vo)))
        oracle_hit += best
        oracle_cand += len(range(0, maxo + 1, 7))
        per_row_recall[round(100.0 * best / len(vo))] += 1
    print("\n【③】逐行 oracle 最优相位（上限）")
    print("   召回 %d / %d = %.4f%%" %
          (oracle_hit, tot_b, 100.0 * oracle_hit / max(1, tot_b)))
    print("   候选密度（候选数/真值边界数，按 mod7=0 全枚举）= %.4f" %
          (oracle_cand / max(1, tot_b)))

    # ---- ⑤ 逐行召回的分布 ----
    print("\n【④】逐行召回率分布（oracle 相位）")
    for k in sorted(per_row_recall):
        print("   %3d%% 命中 %7d 行" % (k, per_row_recall[k]))

    # ---- ⑥ 特殊行：含 marker 或散文混排的行，召回如何 ----
    #   （marker 3/4 字会移相位；散文段会污染偏移）
    print("\n【⑤】行内首段非 verse 的行（marker/散文开头）")
    bad = 0
    bad_ex = []
    for (f, ln, items), vo in zip(rows, row_bounds):
        if not items:
            continue
        first = items[0]
        if first[2] == "verse" and first[0] == 0:
            continue
        # 该行真值 verse 起始偏移是否同余
        rs = set(o % 7 for o in vo)
        if len(rs) > 1:
            bad += 1
            if len(bad_ex) < 8:
                bad_ex.append((f, ln, items[:6], vo[:8]))
    print("   行内 verse 起始偏移 mod7 不唯一的行：%d / %d = %.2f%%" %
          (bad, len(rows), 100.0 * bad / max(1, len(rows))))
    for f, ln, items, vo in bad_ex:
        print("     %s L%d items=%s verse_off=%s" % (f, ln, items[:5], vo[:6]))

    # ---- ⑦ 关键：行首是 verse 且整行纯 verse 的「干净行」占比 ----
    clean = 0
    clean_hit = 0
    clean_b = 0
    for (f, ln, items), vo in zip(rows, row_bounds):
        if not vo:
            continue
        if items[0][2] != "verse" or items[0][0] != 0:
            continue
        # 全部段都是 verse
        if any(k != "verse" for _o, _n, k in items):
            continue
        clean += 1
        rs = set(o % 7 for o in vo)
        if len(rs) == 1:
            clean_hit += 1
            clean_b += len(vo)
    print("\n【⑥】干净行（整行纯 verse，首段起于 offset 0）")
    print("   %d / %d 行 = %.2f%%；其中行内 mod7 唯一的有 %d 行" %
          (clean, len(rows), 100.0 * clean / max(1, len(rows)), clean_hit))
    if clean_b:
        print("   干净行承载的真值边界 %d / %d = %.2f%%" %
              (clean_b, tot_b, 100.0 * clean_b / max(1, tot_b)))


if __name__ == "__main__":
    main()
