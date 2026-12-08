# -*- coding: utf-8 -*-
"""**补字位置：全假设空间枚举 + 对位一致率**（修正 e39 的相似度口径）。

════════════════════════════════════════════════════════════════════
为什么要重做
════════════════════════════════════════════════════════════════════
e39 用 **LCS 相似度**做「移位检验」，报出 1,878 平手 + 22 真歧义。
复核后确认：**这 22 例是 LCS 口径的 artifact**，不是真歧义。

反例（ri=208350）：
    誊 罪宜重怎泛輕 (6)   底 罪宜从重怎从轻 (7)
    真假设 j=2（底本第 3 位「从」被丢）⇒ 输出 罪宜从重怎泛轻
    竞争假设 k=5          ⇒ 输出 罪宜重怎泛从轻
  · LCS 口径：两者**都是 6/7**（LCS 允许字符「跨位匹配」）⇒ 假平手
  · 对位一致率：6/7 vs **4/7** ⇒ 真假设**压倒性胜出**
⇒ ★ **LCS 是子序列度量，允许「错位匹配」；判定「某个字该放在哪一格」
   必须用「对位一致率」**（逐格比，不许跳格）。

════════════════════════════════════════════════════════════════════
本探针：全假设空间
════════════════════════════════════════════════════════════════════
单缺字位行：底本 7 字，OCR 6 字 ⇒ 假设空间 = 「底本哪一位被 OCR 丢掉」= 7 种。
  对每个 k ∈ [0,7)：out_k = ha[:k] + [hb[k]] + ha[k:]
                （底本除第 k 位外，其余 6 位与 OCR 的 6 字**强制一一对应**，
                  顺序单调 ⇒ 无自由度）
  agree_k = #{slot : out_k[slot] == hb[slot]}
判据：真假设 j = miss[0] 必须**唯一最大化** agree。
★ 仍只用「与底本的关系」，**不用任何外部先验**（与 e34 同一独立性标准）。
"""
import argparse, collections, json, os, re, sys
import numpy as np
import opencc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HAN = re.compile(r"[\u4e00-\u9fff]")
_t2s = opencc.OpenCC("t2s")

from build_lhm_fill_table import (grade_misses, ALIGN_NPZ, BASE_JSON, OUT_NPZ,
                                  align_chars)
from lhm_align_dp import load_rows
from lhm_align_line import load_v98_verses


def lcs_len(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else max(cur[j - 1], prev[j])
        prev = cur
    return prev[-1]


def agree(out, hb):
    return sum(1 for i in range(len(hb)) if out[i] == hb[i])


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
        if len(hb) != 7 or len(ha) != 6:
            continue
        pairs, miss, wrong, extra = align_chars(a_s, b_s)
        if len(miss) != 1:
            continue
        if ri not in filled:
            stat["not_filled"] += 1
            continue
        j = miss[0]
        per = grade_misses(a_s, b_s, miss, pairs)
        A_pos = [jj for (jj, g, _, _) in per if g == "A"]
        if j not in A_pos:
            stat["miss_not_A"] += 1
            continue
        stat["tested"] += 1

        outs = []
        for k in range(7):
            out_k = ha[:k] + [hb[k]] + ha[k:]
            outs.append((k, out_k, agree(out_k, hb), lcs_len(out_k, hb)))

        aj = [o[2] for o in outs if o[0] == j][0]
        best = max(o[2] for o in outs)
        alts = [(o[0], o[2]) for o in outs if o[0] != j and o[2] == best]
        if best > aj:
            stat["true_NOT_best"] += 1
            real_amb.append({"ri": ri, "v": v, "j": j, "kind": "true_worse",
                             "teng": txt, "bot": "".join(hb),
                             "true_agree": aj, "best": best,
                             "alts": [(o[0], "".join(o[1]), o[2]) for o in outs]})
        elif alts:
            # 并列最大：若并列者产出**逐字相同** ⇒ 无害平手（记账歧义）
            same_text = all("".join(o[1]) == "".join(outs[j][1])
                            for o in outs if o[0] in [x[0] for x in alts])
            if same_text:
                stat["tied_harmless"] += 1
            else:
                stat["tied_REAL"] += 1
                real_amb.append({"ri": ri, "v": v, "j": j, "kind": "tied_real",
                                 "teng": txt, "bot": "".join(hb),
                                 "true_agree": aj, "best": best,
                                 "alts": [(o[0], "".join(o[1]), o[2]) for o in outs]})
        else:
            stat["true_UNIQUE_best"] += 1

        # 对照：LCS 口径会判成什么样
        lj = [o[3] for o in outs if o[0] == j][0]
        lbest = max(o[3] for o in outs)
        if lbest > lj:
            stat["LCS_true_worse"] += 1
        elif any(o[0] != j and o[3] == lbest for o in outs):
            stat["LCS_tied"] += 1

    t = stat["tested"]
    print("=== 单缺字位行：全假设空间（7 种）+ 对位一致率 ===")
    for k in sorted(stat):
        print("  %-22s %d" % (k, stat[k]))
    ok = stat["true_UNIQUE_best"] + stat["tied_harmless"]
    print("  ⇒ ★ 真假设唯一最优或无害平手: %d / %d = %.4f%%"
          % (ok, t, 100.0 * ok / max(1, t)))
    print("  ⇒ ★ 真歧义(产出不同) %d 例、真假设落败 %d 例"
          % (stat["tied_REAL"], stat["true_NOT_best"]))
    print("  ⇒ 对照 LCS 口径：真假设落败 %d、并列为最优 %d"
          % (stat["LCS_true_worse"], stat["LCS_tied"]))
    if real_amb:
        print("--- 真歧义样本（最多 15 条）---")
        for s in real_amb[:15]:
            print("  ri=%-7d %s 誊=%s 底=%s 真解agree=%d 最优=%d"
                  % (s["ri"], s["kind"], s["teng"], s["bot"],
                     s["true_agree"], s["best"]))
            for k, o, ag in s["alts"]:
                print("        k=%d agree=%d  %s" % (k, ag, o))

if __name__ == "__main__":
    main()
