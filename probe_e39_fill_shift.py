# -*- coding: utf-8 -*-
"""**补字位置移位检验**（补 e34 的覆盖缺口）。

════════════════════════════════════════════════════════════════════
缺口
════════════════════════════════════════════════════════════════════
e34 的「单字替换检验」要求替换源是一个**未配对的底本位**
（= 另一个缺字位）⇒ **只覆盖「多缺字位」行**（6,430 行）。
而 **21,318 行「单缺字位」行**（占补字量 77%）**从未被置换检验覆盖**
⇒ 证据链上「A 级位置是唯一解」这句话对主体部分**缺一环**。

════════════════════════════════════════════════════════════════════
本探针：单缺字位的**移位检验**
════════════════════════════════════════════════════════════════════
单缺字位行：底本 7 字，OCR 6 字，缺字位 j（底本下标）。
  正解   = ha[0..j-1] + b[j] + ha[j..5]
  假解 j' = ha[0..j'-1] + b[j] + ha[j'..5]   （= 「缺字其实发生在 j'」）
判据：sim(正解)  必须 **严格大于** 所有 sim(假解 j'≠j)。
  ⇒ 若有假解同样好 ⇒ 位置不可区分 ⇒ 判据不成立。
  ⇒ 全部严格大于 ⇒ 位置唯一。
★ 只依赖「与底本的 LCS 相似度」，不用任何外部先验（与 e34 同一独立性标准）。
"""
import argparse, collections, json, os, re, sys
import numpy as np
import opencc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.dirname(os.path.abspath(__file__))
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
    samples = []
    for ri, (txt, pi, li) in enumerate(rows):
        if ri >= len(row2v):
            break
        v = int(row2v[ri])
        if v < 0:
            continue
        a_s = _t2s.convert(txt)
        b_s = _t2s.convert(vtexts[v])
        ha, hb = HAN.findall(a_s), HAN.findall(b_s)
        if len(hb) < 7 or len(ha) >= len(hb):
            continue
        pairs, miss, wrong, extra = align_chars(a_s, b_s)
        if not miss:
            continue
        per = grade_misses(a_s, b_s, miss, pairs)
        A_pos = [j for (j, g, _, _) in per if g == "A"]
        if not A_pos:
            continue
        if len(miss) != 1:
            stat["skip_multimiss"] += 1
            continue
        if ri not in filled:
            stat["skip_notfilled"] += 1
            continue
        j = miss[0]
        if j != A_pos[0]:
            stat["skip_A_ne_miss"] += 1
            continue
        stat["tested"] += 1

        correct = ha[:j] + [hb[j]] + ha[j:]
        sim_c = lcs_len(correct, hb) / max(1, len(hb))
        best_alt = -1.0
        best_j = None
        ties = []
        for jp in range(len(hb)):
            if jp == j:
                continue
            alt = ha[:jp] + [hb[j]] + ha[jp:]
            s = lcs_len(alt, hb) / max(1, len(hb))
            if s > best_alt:
                best_alt = s
                best_j = jp
            if abs(s - sim_c) < 1e-9:
                ties.append(jp)
        if sim_c > best_alt + 1e-9:
            stat["strictly_best"] += 1
        elif abs(sim_c - best_alt) < 1e-9:
            # ★ 平手细分：**填出来的字符串是否相同**？
            #   相同 ⇒ 「缺字发生在哪个下标」只是**记账歧义**，
            #           产出的正文**逐字一致** ⇒ 无害。
            #   不同 ⇒ 真歧义 ⇒ 该位不可信。
            benign = True
            for jp in ties:
                alt = ha[:jp] + [hb[j]] + ha[jp:]
                if alt != correct:
                    benign = False
                    break
            stat["tied_benign" if benign else "tied_real"] += 1
            if benign and len(samples) < 20:
                samples.append({"ri": ri, "v": v, "j": j, "teng": txt,
                                "bot": hb, "ties": ties,
                                "note": "benign(产出逐字相同)"})
            elif (not benign):
                samples.append({"ri": ri, "v": v, "j": j, "teng": txt,
                                "bot": hb, "ties": ties,
                                "correct": "".join(correct),
                                "note": "REAL(产出不同)"})
        else:
            stat["not_best"] += 1
            if len(samples) < 40:
                samples.append({"ri": ri, "v": v, "j": j, "teng": txt,
                                "bot": hb, "best_j": best_j,
                                "sim_c": sim_c, "sim_alt": best_alt})
    print("=== 单缺字位行的移位检验 ===")
    for k in sorted(stat):
        print("  %-20s %d" % (k, stat[k]))
    t = stat["tested"]
    print("  ⇒ 严格最优 %d / %d = %.4f%%"
          % (stat["strictly_best"], t, 100.0 * stat["strictly_best"] / max(1, t)))
    print("  ⇒ 平手(无害,产出逐字相同) %d / 平手(真歧义) %d / 落后 %d"
          % (stat["tied_benign"], stat["tied_real"], stat["not_best"]))
    print("  ⇒ ★ 位置唯一（含无害平手）: %d / %d = %.4f%%"
          % (stat["strictly_best"] + stat["tied_benign"], t,
             100.0 * (stat["strictly_best"] + stat["tied_benign"]) / max(1, t)))
    if samples:
        print("--- 样本 ---")
        for s in samples:
            if s.get("note","").startswith("REAL"):
                print("  ri=%-6d j=%d 誊=%s 底=%s 正解=%s 平手位=%s"
                  % (s["ri"], s["j"], s["teng"], "".join(s["bot"]),
                     s.get("correct",""), s["ties"]))

if __name__ == "__main__":
    main()
