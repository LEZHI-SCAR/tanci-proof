# -*- coding: utf-8 -*-
"""**补字决策依据汇总**（决定「补哪些行、补几位」的量化依据）。

════════════════════════════════════════════════════════════════════
三种候选口径
════════════════════════════════════════════════════════════════════
① 现行：每行补 **1 位**（A 级位）—— m=1 行 6→7 字，m=2 行 5→6 字，m=3 行 4→5 字
② 保守：只补 **m=1** 的 A 级行（21,318 行）—— 位置是「推导」出来的
③ 全位：m≥2 行**补全部缺位**（7 字）—— 需先验证「全补」是否被数据唯一确定

本探针逐项测量：
  A. 被补行的 m 分布
  B. m=1 行：位置唯一性（对位一致率，全假设空间）
  C. m≥2 行：**全补**假设空间里，「所有完美假设」是否给出**同一个输出**
     ⇒ 唯一确定 ⇒ 可全补；否则 ⇒ 全补不可靠
  D. 7 字句 / 碎句 收益对比（三种口径）
"""
import argparse, collections, itertools, json, os, re, sys
import numpy as np
import opencc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HAN = re.compile(r"[\u4e00-\u9fff]")
_t2s = opencc.OpenCC("t2s")

from build_lhm_fill_table import (grade_misses, ALIGN_NPZ, BASE_JSON, OUT_NPZ,
                                  align_chars)
from lhm_align_dp import load_rows
from lhm_align_line import load_v98_verses

Z = np.load(OUT_NPZ, allow_pickle=True)
FILL_RI = Z["ri"].tolist()
FILL_POS = Z["pos"].tolist()
FILL_CH = Z["ch_t"].tolist()


def build_one(M, j, ha, hb):
    """只补 j 这一位（M 为全部缺位）。"""
    covered = [i for i in range(len(hb)) if i not in M or i == j]
    out, hi = [], 0
    for pos in covered:
        if pos == j:
            out.append(hb[j])
        else:
            out.append(ha[hi]); hi += 1
    return out


def build_all(M, ha, hb):
    """把 M 里所有缺位都补上 ⇒ 输出长度 = len(hb)。"""
    covered = [i for i in range(len(hb)) if i not in M]
    out, hi = [], 0
    for pos in range(len(hb)):
        if pos in M:
            out.append(hb[pos])
        else:
            out.append(ha[hi]); hi += 1
    return out


def agree(x, y):
    return sum(1 for i in range(len(y)) if x[i] == y[i])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    pages = json.load(open(BASE_JSON, encoding="utf-8"))["pages"]
    if a.limit:
        pages = pages[:a.limit]
    rows = load_rows(pages)
    verses = load_v98_verses(verbose=False)
    vtexts = [v[1] for v in verses]
    z = np.load(ALIGN_NPZ, allow_pickle=True)
    row2v = z["row2v"]
    filled = collections.defaultdict(list)
    for r, p, c in zip(FILL_RI, FILL_POS, FILL_CH):
        filled[int(r)].append((int(p), c))

    stat = collections.Counter()
    det_samples = []
    amb_samples = []
    for ri, (txt, pi, li) in enumerate(rows):
        if ri >= len(row2v):
            break
        v = int(row2v[ri])
        if v < 0:
            continue
        a_s = _t2s.convert(txt)
        b_s = _t2s.convert(vtexts[v])
        ha, hb = HAN.findall(a_s), HAN.findall(b_s)
        if len(hb) != 7:
            continue
        pairs, miss, wrong, extra = align_chars(a_s, b_s)
        if not miss:
            continue
        m = len(miss)
        if len(ha) != 7 - m:
            continue
        if ri not in filled:
            continue
        M = tuple(sorted(miss))
        j = filled[ri][0][0]
        stat["m%d" % m] += 1

        if m == 1:
            # ---- B. 位置唯一性（全假设空间 + 对位一致率）----
            cands = []
            best = -1
            for k in range(7):
                out_k = build_one((k,), k, ha, hb)
                ref = list(hb)
                ag = agree(out_k, ref)
                if ag > best:
                    best, cands = ag, [(k, out_k)]
                elif ag == best:
                    cands.append((k, out_k))
            alts = [c for c in cands if c[0] != j]
            if best > agree(build_one(M, j, ha, hb), list(hb)):
                stat["m1_true_worse"] += 1
            elif alts and all("".join(c[1]) == "".join(build_one(M, j, ha, hb))
                              for c in alts):
                stat["m1_tied_harmless"] += 1
            elif alts:
                stat["m1_tied_REAL"] += 1
                amb_samples.append({"ri": ri, "teng": txt, "bot": "".join(hb)})
            else:
                stat["m1_UNIQUE"] += 1
        else:
            # ---- C. 「全补」是否被数据唯一确定 ----
            perfect = set()
            for Mp in itertools.combinations(range(7), m):
                outp = build_all(Mp, ha, hb)
                if outp == list(hb):
                    perfect.add("".join(outp))
            stat["m%d_full_perfect_sets" % m] += len(perfect)
            if len(perfect) == 1:
                stat["m%d_full_DETERMINED" % m] += 1
            elif len(perfect) == 0:
                stat["m%d_full_none" % m] += 1
            else:
                stat["m%d_full_AMBIG" % m] += 1
                if len(amb_samples) < 15:
                    amb_samples.append({"ri": ri, "teng": txt, "bot": "".join(hb),
                                        "outs": sorted(perfect)})
            # 现行口径（只补 1 位）在这个行上的对位一致率
            out_one = build_one(M, j, ha, hb)
            ref_one = [hb[p] for p in range(7) if p not in M or p == j]
            stat["m%d_one_agree_sum" % m] += agree(out_one, ref_one)

    print("=== 被补行分布 ===")
    for k in sorted(stat):
        print("  %-24s %d" % (k, stat[k]))
    print()
    print("  ⇒ m=1 行位置唯一性: UNIQUE %d / 无害平手 %d / 真歧义 %d / 落败 %d"
          % (stat["m1_UNIQUE"], stat["m1_tied_harmless"],
             stat["m1_tied_REAL"], stat["m1_true_worse"]))
    print("  ⇒ m=2 行「全补」: 唯一确定 %d / 多解 %d / 无完美解 %d"
          % (stat["m2_full_DETERMINED"], stat["m2_full_AMBIG"], stat["m2_full_none"]))
    print("  ⇒ m=3 行「全补」: 唯一确定 %d / 多解 %d / 无完美解 %d"
          % (stat["m3_full_DETERMINED"], stat["m3_full_AMBIG"], stat["m3_full_none"]))
    if amb_samples:
        print("--- 歧义样本 ---")
        for s in amb_samples[:10]:
            print("  ri=%-7d 誊=%s 底=%s %s"
                  % (s["ri"], s["teng"], s["bot"], s.get("outs", "")))

if __name__ == "__main__":
    main()
