# -*- coding: utf-8 -*-
"""**补字位置：全部 27,768 行的全假设空间检验（对位一致率）**。

在 e40 基础上扩到**多缺字位行**（{A,C} 5,620 + {A,B} 830）。
假设空间 = 「底本哪 m 位被 OCR 丢掉」，m = 该行缺字位数 ⇒ C(7,m) 种。
  对每个候选组合 K（|K|=m）：
    其余 7−m 位与 OCR 的 7−m 字**强制一一对应**（顺序单调 ⇒ 无自由度）；
    out_K = 把 hb[k]（k∈K，按位序）插回 OCR 的对应槽位；
    agree_K = #{slot : out_K[slot] == hb[slot]}
判据：真组合 K*（对齐的 miss 集）必须**最大化** agree；
      若并列，则并列者若产出**逐字相同** ⇒ 无害平手（仅记账歧义）。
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


def agree(out, hb):
    return sum(1 for i in range(len(hb)) if out[i] == hb[i])


def build_out(ha, hb, K):
    """K = 底本被丢的位（升序）。返回 out（长度 7）。"""
    K = sorted(K)
    rest = [i for i in range(len(hb)) if i not in K]   # 其余位（升序）
    # ha[i] ↔ rest[i]（强制一一对应）
    out = []
    hi = 0
    ri = 0
    for pos in range(len(hb)):
        if pos in K:
            out.append(hb[pos])
        else:
            out.append(ha[ri])
            ri += 1
    assert ri == len(ha), (len(ha), ri)
    return out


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
        stat["tested_m%d" % m] += 1

        K_true = tuple(sorted(miss))
        out_true = build_out(ha, hb, K_true)
        a_true = agree(out_true, hb)

        best = -1
        cands = []
        for K in itertools.combinations(range(7), m):
            out_k = build_out(ha, hb, K)
            ag = agree(out_k, hb)
            if ag > best:
                best = ag
                cands = [(K, out_k, ag)]
            elif ag == best:
                cands.append((K, out_k, ag))
        alts = [c for c in cands if c[0] != K_true]
        if best > a_true:
            stat["true_NOT_best"] += 1
            real_amb.append({"ri": ri, "v": v, "kind": "true_worse", "m": m,
                             "teng": txt, "bot": "".join(hb),
                             "true_agree": a_true, "best": best,
                             "cands": [(c[0], "".join(c[1]), c[2]) for c in cands]})
        elif alts:
            if all("".join(c[1]) == "".join(out_true) for c in alts):
                stat["tied_harmless"] += 1
            else:
                stat["tied_REAL"] += 1
                real_amb.append({"ri": ri, "v": v, "kind": "tied_real", "m": m,
                                 "teng": txt, "bot": "".join(hb),
                                 "true_agree": a_true, "best": best,
                                 "cands": [(c[0], "".join(c[1]), c[2]) for c in cands]})
        else:
            stat["true_UNIQUE_best"] += 1

    t = sum(v for k, v in stat.items() if k.startswith("tested_m"))
    print("=== 全部被补行：全假设空间 + 对位一致率 ===")
    for k in sorted(stat):
        print("  %-22s %d" % (k, stat[k]))
    ok = stat["true_UNIQUE_best"] + stat["tied_harmless"]
    print("  ⇒ ★ 位置唯一（唯一最优或无害平手）: %d / %d = %.4f%%"
          % (ok, t, 100.0 * ok / max(1, t)))
    print("  ⇒ ★ 真歧义（产出不同）%d 例 / 真假设落败 %d 例"
          % (stat["tied_REAL"], stat["true_NOT_best"]))
    if real_amb:
        print("--- 真歧义样本 ---")
        for s in real_amb[:20]:
            print("  ri=%-7d %s m=%d 誊=%s 底=%s 真解agree=%d 最优=%d"
                  % (s["ri"], s["kind"], s["m"], s["teng"], s["bot"],
                     s["true_agree"], s["best"]))
            for K, o, ag in s["cands"]:
                print("        K=%s agree=%d  %s" % (K, ag, o))

if __name__ == "__main__":
    main()
