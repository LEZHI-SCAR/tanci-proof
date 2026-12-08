# -*- coding: utf-8 -*-
"""**补字位置：与生产口径一致的全假设空间检验**。

════════════════════════════════════════════════════════════════════
口径修正（e41 的假设空间与生产不一致）
════════════════════════════════════════════════════════════════════
e41 假设「m 个缺位**全部**补上」⇒ 输出 7 字。
但**生产只补 A 级那一位**（实测：27,768 位 / 27,768 行，**每行恰好 1 位**）
⇒ m=2 的行输出只有 **6 字**（另 1 位仍缺）⇒ e41 的比较基准错了。

本探针严格按生产建模：
  假设 = (M', j')：M' = 底本被丢的 m 个位；j' = 其中**被补的那一位**（A 级）。
  其余位 ⇒ ha[i] ↔ (hb 去掉 M'\{j'})[i]（强制一一对应、顺序单调）。
  参考串 ref = hb 去掉 M'\{j'}（长度 8−m）
  输出 out = ha 中在 j' 对应的槽位插入 hb[j']（长度 8−m）
  agree  = #{slot : out[slot] == ref[slot]}
判据：真假设 (M_true, j_A_true) 必须最大化 agree；
      并列者若产出**逐字相同** ⇒ 无害平手。
★ 只用「与底本的关系」，不用任何外部先验。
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


def build(M, j, ha, hb):
    """返回 (out, ref)：只补 j 这一位，其余缺位保持缺失。"""
    covered = [i for i in range(len(hb)) if i not in M or i == j]
    # ha[i] ↔ covered 中第 i 个（covered 已含 j）
    # 输出槽位顺序 = covered 的顺序；j 处插 hb[j]
    out = []
    ref = []
    hi = 0
    for pos in covered:
        ref.append(hb[pos])
        if pos == j:
            out.append(hb[j])
        else:
            out.append(ha[hi])
            hi += 1
    assert hi == len(ha), (len(ha), hi)
    return out, ref


def agree(out, ref):
    return sum(1 for i in range(len(ref)) if out[i] == ref[i])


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
    filled = set(np.load(OUT_NPZ, allow_pickle=True)["ri"].tolist())

    stat = collections.Counter()
    real_amb = []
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
            stat["len_mismatch"] += 1
            continue
        if ri not in filled:
            stat["not_filled"] += 1
            continue
        per = grade_misses(a_s, b_s, miss, pairs)
        A_pos = [jj for (jj, g, _, _) in per if g == "A"]
        if not A_pos:
            stat["no_A"] += 1
            continue
        j_true = A_pos[0]
        M_true = tuple(sorted(miss))
        out_true, ref_true = build(M_true, j_true, ha, hb)
        a_true = agree(out_true, ref_true)
        stat["tested_m%d" % m] += 1

        cands = []
        best = -1
        for M in itertools.combinations(range(7), m):
            for j in M:
                out_k, ref_k = build(M, j, ha, hb)
                ag = agree(out_k, ref_k)
                if ag > best:
                    best = ag
                    cands = [(M, j, out_k, ref_k, ag)]
                elif ag == best:
                    cands.append((M, j, out_k, ref_k, ag))
        alts = [c for c in cands if not (c[0] == M_true and c[1] == j_true)]
        if best > a_true:
            stat["true_NOT_best"] += 1
            real_amb.append({"ri": ri, "v": v, "kind": "true_worse", "m": m,
                             "teng": txt, "bot": "".join(hb),
                             "true": "".join(out_true), "a_true": a_true,
                             "cands": [(c[0], c[1], "".join(c[2]), c[4]) for c in cands]})
        elif alts:
            if all("".join(c[2]) == "".join(out_true) for c in alts):
                stat["tied_harmless"] += 1
            else:
                stat["tied_REAL"] += 1
                real_amb.append({"ri": ri, "v": v, "kind": "tied_real", "m": m,
                                 "teng": txt, "bot": "".join(hb),
                                 "true": "".join(out_true), "a_true": a_true,
                                 "cands": [(c[0], c[1], "".join(c[2]), c[4]) for c in cands]})
        else:
            stat["true_UNIQUE_best"] += 1

    t = sum(v for k, v in stat.items() if k.startswith("tested_m"))
    print("=== 与生产口径一致的全假设空间检验 ===")
    for k in sorted(stat):
        print("  %-22s %d" % (k, stat[k]))
    ok = stat["true_UNIQUE_best"] + stat["tied_harmless"]
    print("  ⇒ ★ 位置唯一（唯一最优或无害平手）: %d / %d = %.4f%%"
          % (ok, t, 100.0 * ok / max(1, t)))
    print("  ⇒ ★ 真歧义（产出不同）%d 例 / 真假设落败 %d 例"
          % (stat["tied_REAL"], stat["true_NOT_best"]))
    for s in real_amb[:12]:
        print("  ri=%-7d %s m=%d 誊=%s 底=%s 真解=%s(agree=%d)"
              % (s["ri"], s["kind"], s["m"], s["teng"], s["bot"], s["true"], s["a_true"]))
        for M, j, o, ag in s["cands"]:
            print("        M=%s j=%d agree=%d  %s" % (M, j, ag, o))

if __name__ == "__main__":
    main()
