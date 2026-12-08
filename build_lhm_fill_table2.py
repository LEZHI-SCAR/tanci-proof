# -*- coding: utf-8 -*-
"""**两段式 A 级补字表**（E-4j 修订版 v2）。

════════════════════════════════════════════════════════════════════
为什么做 v2
════════════════════════════════════════════════════════════════════
v1（`build_lhm_fill_table.py`）的规则是「每行补 A 级那 1 位」。
复核后发现（`probe_e40/e41/e42/e43`）**两处口径问题**：

① **相似度口径错**：v1 的验证（e34）用 **LCS 相似度**，
   而 LCS 是**子序列**度量、允许字符「跨位匹配」⇒ 判「某字该放哪一格」会
   造出大量**假平手**（实测 9,435 例，占 44.3%）。
   ⇒ 正确度量是 **对位一致率**（逐格比，不许跳格）。
② **假设空间与生产不一致**：v1 的生产是「每行只补 1 位」，
   而 v1 的验证 e34/e41 在枚举「m 个缺位**全部**补上」的方案 ⇒ 比较基准错位。

v2 规则（**每一条补字都由数据推导，不含择优规则**）：
  ── Tier 1（单缺字位行，m=1）：
     枚举 7 个假设（底本哪一位被丢）⇒ out_k = ha[:k]+hb[k]+ha[k:]；
     用**对位一致率**取 argmax；要求
       ① 该位是 **A 级**（左右各 ≥2 字连续精确匹配）—— 人类可读的锚定判据；
       ② 该位在 argmax 中**唯一**（或并列者产出**逐字相同** ⇒ 无害平手）。
  ── Tier 2（多缺字位行，m≥2）：
     枚举全部 C(7,m) 个缺位组合 ⇒ **整行复原** out(M)；
     只保留 out(M) **逐字等于底本该行**的 M；
     要求这些 M 给出**同一个输出**（唯一确定）⇒ 补**全部**缺位。
     ⇒ 输出 = 底本原文，但证据是「OCR 行 = 底本行减去这几个字」⇒ **纯复原，非篡改**。

工程约束（沿用 v1）：
  · 补字后该行必须仍 **≤ 7 格**（否则 R1 整列一句 → R2 串列切分，段结构改变）
  · 补字行 **必不可能是串列**（行字数 < 7 ⇒ 串列恒 ≥ 8 格）⇒ `split_map.npz` 不受影响
  · 字形**投票**（正文跟随 OCR 实际字形）；真·多对一（11 组）单列待人工确认
"""
import argparse
import collections
import itertools
import json
import os
import re
import sys
import time

import numpy as np
import opencc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.dirname(os.path.abspath(__file__))
HAN = re.compile(r"[\u4e00-\u9fff]")
_t2s = opencc.OpenCC("t2s")
_s2t = opencc.OpenCC("s2t")

ALIGN_NPZ = os.path.join(BASE, "work", "lhm_align_page", "line_map12mr.npz")
BASE_JSON = os.path.join(BASE, "work", "lhm_teng_base3.json")
OUT_NPZ = os.path.join(BASE, "work", "lhm_fill_A2.npz")
OUT_JSON = os.path.join(BASE, "work", "lhm_fill_A2.json")


# --------------------------------------------------------------- 对齐
# ★★ 直接复用 v1 成品的实现（位并行向量版 NW：匹配 +2 / 不匹配 −1 / 空位 −1）。
#   **不要另写 DP** —— 自写版与成品的 tie-break 不同 ⇒ 结果会漂移
#   （MEMORY 教训 23：诊断脚本不要另写 N-W/DP，从成品脚本取比对函数）。
from build_lhm_fill_table import align_chars, grade_misses   # noqa: E402


def agree(x, y):
    """对位一致率（逐格比，不许跳格）。"""
    return sum(1 for i in range(min(len(x), len(y))) if x[i] == y[i])


def restore_all(M, ha, hb):
    """把 M（底本被丢的位）全部补上 ⇒ 输出长度 = len(hb)。

    返回 (out, ins_map)：ins_map[k] = 把 hb[k] 插进 ha 的哪个下标。
    """
    covered = [i for i in range(len(hb)) if i not in M]
    ins_map = {}
    hi = 0
    for pos in range(len(hb)):
        if pos in M:
            ins_map[pos] = hi
        else:
            hi += 1
    out = []
    hi = 0
    for pos in range(len(hb)):
        if pos in M:
            out.append(hb[pos])
        else:
            out.append(ha[hi])
            hi += 1
    return out, ins_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-npz", default=OUT_NPZ)
    ap.add_argument("--out-json", default=OUT_JSON)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    t0 = time.time()
    from lhm_align_dp import load_rows
    from lhm_align_line import load_v98_verses

    pages = json.load(open(BASE_JSON, encoding="utf-8"))["pages"]
    if a.limit:
        pages = pages[:a.limit]
    rows = load_rows(pages)
    verses = load_v98_verses(verbose=False)
    vtexts = [v[1] for v in verses]

    z = np.load(ALIGN_NPZ, allow_pickle=True)
    row2v = z["row2v"]

    # ---------------- 字形投票（按字形本身计数，不按 t2s 归并） ----------------
    shape_vote = collections.defaultdict(collections.Counter)
    for (rtxt, pi0, li0) in rows:
        for ch in HAN.findall(rtxt):
            s = _t2s.convert(ch)
            shape_vote[s][ch] += 1
    dom_shape = {}
    for s, cnt in shape_vote.items():
        best = max(cnt.items(), key=lambda x: (x[1], x[0] != s))
        dom_shape[s] = best[0]

    # 真·多对一（一个简体 → 多个繁体）= s2t 反查，全书仅 11 组
    _rev = collections.defaultdict(set)
    for _i in range(0x4E00, 0x9FA6):
        _c = chr(_i)
        _t = _s2t.convert(_c)
        if _t != _c and len(_t) == 1:
            _rev[_t].add(_c)
    ambiguous_shape = collections.defaultdict(collections.Counter)
    for _s, _forms in _rev.items():
        if len(_forms) > 1:
            for _f in _forms:
                ambiguous_shape[_s][_f] = shape_vote.get(_s, {}).get(_f, 0)

    out_ri, out_pos, out_s, out_t, out_v, out_bj, out_ml = [], [], [], [], [], [], []
    out_tier = []
    stat = collections.Counter()
    multi_hits = collections.Counter()
    samples = []

    for ri, (txt, pi, li) in enumerate(rows):
        if ri >= len(row2v):
            break
        v = int(row2v[ri])
        if v < 0:
            stat["no_align"] += 1
            continue
        a_s = _t2s.convert(txt)
        b_s = _t2s.convert(vtexts[v])
        ha, hb = HAN.findall(a_s), HAN.findall(b_s)
        if len(hb) < 7:
            stat["bot_short"] += 1
            continue
        if len(ha) >= len(hb):
            stat["not_short"] += 1
            continue
        pairs, miss, wrong, extra = align_chars(a_s, b_s)
        if not miss:
            stat["no_miss"] += 1
            continue
        m = len(miss)
        per = grade_misses(a_s, b_s, miss, pairs)
        A_pos = [j for (j, g, _, _) in per if g == "A"]

        plan = None          # [(ins_index, bottom_index)]  —— 本行要补的位
        tier = None

        if len(hb) == 7 and len(ha) == 7 - m:
            # ============ Tier 1：单缺字位 ============
            if m == 1:
                if not A_pos:
                    stat["t1_no_A"] += 1
                    continue
                j = A_pos[0]
                outs = []
                for k in range(7):
                    ok = ha[:k] + [hb[k]] + ha[k:]
                    outs.append((k, ok, agree(ok, hb)))
                aj = [o[2] for o in outs if o[0] == j][0]
                best = max(o[2] for o in outs)
                alts = [o for o in outs if o[0] != j and o[2] == best]
                if best > aj:
                    stat["t1_true_not_best"] += 1
                    continue
                if alts and not all(o[1] == outs[[x[0] for x in outs].index(j)][1]
                                    for o in alts):
                    stat["t1_tied_real"] += 1
                    continue
                if alts:
                    stat["t1_tied_harmless"] += 1
                else:
                    stat["t1_unique"] += 1
                pib_sorted = sorted(ib for (_, ib) in pairs)
                ins = sum(1 for ib in pib_sorted if ib < j)
                plan = [(ins, j)]
                tier = "T1"
                stat["t1_rows"] += 1
            # ============ Tier 2：多缺字位 → 整行复原 ============
            else:
                perfect = []
                for Mp in itertools.combinations(range(7), m):
                    outp, insmap = restore_all(set(Mp), ha, hb)
                    if outp == list(hb):
                        perfect.append((Mp, tuple(outp), insmap))
                outs_distinct = set(p[1] for p in perfect)
                if not perfect:
                    stat["t2_no_perfect"] += 1
                    continue
                if len(outs_distinct) != 1:
                    stat["t2_ambiguous"] += 1
                    continue
                Mp, _, insmap = perfect[0]
                plan = sorted((insmap[k], k) for k in Mp)
                tier = "T2"
                stat["t2_rows"] += 1
                stat["t2_m%d" % m] += 1
        else:
            # 兜底：底本韵句 ≠ 7 字 ⇒ 只用 A 级 1 位（v1 口径）
            if not A_pos:
                stat["fb_no_A"] += 1
                continue
            pib_sorted = sorted(ib for (_, ib) in pairs)
            plan = [(sum(1 for ib in pib_sorted if ib < j), j) for j in A_pos]
            tier = "FB"

        if not plan:
            stat["no_plan"] += 1
            continue
        # ★ 工程约束：补字后该行必须仍 ≤ 7 格
        if len(ha) + len(plan) > 7:
            stat["skip_over7"] += 1
            continue

        stat["rows_filled"] += 1
        stat["tier_" + tier] += 1
        # ★★ 自校验：从 OCR 原文 + 补字表**重建**整行，与底本逐字比对。
        #    Tier 2 行的判据本身就是「重建 == 底本」⇒ 必须恒成立；
        #    Tier 1 行则核对「重建长度 == 7」且「补字落在推导位」。
        _rec = list(ha)
        # ★ 与生产端**完全同序**（插入下标倒序；同下标按底本位倒序）
        for ins, j in sorted(plan, key=lambda x: (-x[0], -x[1])):
            _rec.insert(ins, b_s[j])
        if len(_rec) != 7:
            stat["selfchk_bad_len"] += 1
        if tier == "T2" and _rec != list(hb):
            stat["selfchk_T2_MISMATCH"] += 1
        if tier == "T1":
            _exp = list(ha[:plan[0][0]]) + [hb[plan[0][1]]] + list(ha[plan[0][0]:])
            if _exp != _rec:
                stat["selfchk_T1_MISMATCH"] += 1
        for ins, j in plan:
            ch_s = b_s[j]
            ch_t = dom_shape.get(ch_s, ch_s)
            is_multi = 1 if ch_s in ambiguous_shape else 0
            if is_multi:
                multi_hits[ch_s] += 1
            out_ri.append(ri)
            out_pos.append(ins)
            out_s.append(ch_s)
            out_t.append(ch_t)
            out_v.append(v)
            out_bj.append(j + 1)
            out_ml.append(is_multi)
            out_tier.append(1 if tier == "T1" else (2 if tier == "T2" else 0))
            stat["chars_filled"] += 1
        stat["rows_to7" if len(ha) + len(plan) == 7 else "rows_other"] += 1
        if len(samples) < 40 and ri % 53 == 0:
            samples.append({
                "ri": ri, "v": v, "tier": tier,
                "teng": _s2t.convert(txt)[:16],
                "bot": _s2t.convert(vtexts[v])[:16],
                "ins": [p[0] for p in plan],
                "fill": [_s2t.convert(b_s[p[1]]) for p in plan],
            })

    np.savez_compressed(
        a.out_npz,
        ri=np.array(out_ri, dtype=np.int32),
        pos=np.array(out_pos, dtype=np.int32),
        ch_s=np.array(out_s, dtype="<U4"),
        ch_t=np.array(out_t, dtype="<U4"),
        v=np.array(out_v, dtype=np.int32),
        bj=np.array(out_bj, dtype=np.int32),
        multi=np.array(out_ml, dtype=np.int8),
        tier=np.array(out_tier, dtype=np.int8),
    )

    print("=== 两段式 A 级补字表 ===")
    for k in sorted(stat):
        print("  %-20s %d" % (k, stat[k]))
    print()
    print("  输出 npz：%s" % a.out_npz)
    print("  补字字数 %d，涉及行 %d" % (len(out_ri), stat["rows_filled"]))
    print()
    print("=== ★ 多对一字形命中（票数无法区分 ⇒ 需人工确认）===")
    if multi_hits:
        for ch, c in multi_hits.most_common():
            cands = ambiguous_shape.get(ch, {})
            ctxt = " / ".join("%s(%d)" % (f, n) for f, n in
                              sorted(cands.items(), key=lambda x: -x[1]))
            print("  %s → %s   补字 %d 次" % (ch, ctxt, c))
    else:
        print("  无（多对一字形 0 命中）")
    print()
    print("--- 样例 ---")
    for s in samples[:20]:
        print("  [%s] 誊=%-16s 底=%-16s 插入位=%-10s 补字=%s"
              % (s["tier"], s["teng"], s["bot"], s["ins"], s["fill"]))

    rep = {
        "stat": dict(stat),
        "n_chars": len(out_ri),
        "n_rows": stat["rows_filled"],
        "multi_hits": dict(multi_hits),
        "samples": samples,
    }
    with open(a.out_json, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print()
    print("耗时 %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
