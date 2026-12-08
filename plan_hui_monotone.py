# -*- coding: utf-8 -*-
"""《筆生花》回目定位 —— 带**单调性约束**的最终版。

问题
----
merge_couplets_and_plan.py 定位出 32/32，但有几处明显越界：
第 14 回落到 p1271、第 18 回到 p1305（比第 31 回还靠后）——
这是「首联片段在全书中误命中」造成的。

约束
----
回目标题在书中的**页码严格递增**（第 N 回一定在第 N+1 回之前）。
用**动态规划**在候选集合上求最优单调序列：

  maximize  Σ score(v, candidate)  -  λ * (位置偏移惩罚)
  s.t.      cand[1].page < cand[2].page < ... < cand[32].page

候选来源：
  A. 首联命中（score = 命中片段数）
  B. 回号残片（第X回 形态的 unit）
  C. 两者相邻（回号残片在首联 ±3 内）

用「最长递增子序列 + 局部搜索」实现，无需穷举。
"""
import os, sys, re, json, collections, itertools

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import paths
from zhconv import to_simplified

BA = os.path.join(BASE, "work", "book_base.json")
CP = os.path.join(BASE, "work", "bsf_couplets_merged.json")
OUT = os.path.join(BASE, "work", "bsf_hui_final_plan.json")

CN = "零一二三四五六七八九"
DIGIT_FIX = {"吉": "十", "士": "十", "土": "十", "於": "十", "千": "十",
             "丗": "卅", "廿": "二十", "弍": "二", "弎": "三", "弌": "一",
             "元": "九", "尺": "九", "允": "九", "外": "九", "丸": "九",
             "式": "八", "大": "六", "公": "六", "其": "七", "兮": "三"}
HAN = re.compile(r"[㐀-䶿一-鿿]")
HUI_FRAG = re.compile(r"第?[0-9一二三四五六七八九十百零兩两吉丗廿卅元尺允外式大公其兮丸]{1,6}回?")


def cv(s):
    s = "".join(DIGIT_FIX.get(c, c) for c in s)
    if s.isdigit():
        return int(s)
    if "卅" in s:
        a = s.replace("卅", "")
        return 30 + (cv(a) if a else 0)
    if len(s) == 1:
        return CN.index(s) if s in CN else 0
    if s.count("十") == 1:
        a, b = s.split("十", 1)
        av = CN.index(a) if a and a in CN else 1
        bv = CN.index(b) if b and b in CN else 0
        return av * 10 + bv
    return 0


def main():
    d = json.load(open(BA, encoding="utf-8"))
    pages = [p for p in d["pages"] if p["p"] > 12]
    flow = []
    for pg in pages:
        for i, u in enumerate(pg["u"]):
            h = "".join(HAN.findall(u))
            flow.append((pg["p"], i, u, to_simplified(h)))

    coup = {int(k): to_simplified(v) for k, v in
            json.load(open(CP, encoding="utf-8")).items()}

    # ---- 候选生成 ----
    cands = collections.defaultdict(list)     # 回次 -> [(page, ui, score, kind)]
    for v, cp in coup.items():
        if not cp:
            continue
        frags = [cp[i:i + 2] for i in range(0, max(1, len(cp) - 1))]
        for k, (p, i, u, h) in enumerate(flow):
            if len(h) < 2:
                continue
            sc = sum(1 for fr in frags if fr in h)
            if sc >= 2:
                cands[v].append((p, i, sc, "首联"))
    # 回号残片
    frag_at = collections.defaultdict(list)  # 回次 -> [flow_idx]
    for k, (p, i, u, h) in enumerate(flow):
        for m in HUI_FRAG.finditer(u):
            vv = cv(m.group(0).replace("第", "").replace("回", ""))
            if 1 <= vv <= 32:
                frag_at[vv].append(k)
    for v, ks in frag_at.items():
        for k in ks:
            cands[v].append((flow[k][0], flow[k][1], 1.0, "回号"))

    print("候选数:", {v: len(c) for v, c in sorted(cands.items())})

    # ---- 贪心 + 单调性 DP ----
    # 目标：选 32 个 (v -> 候选)，页码严格递增，总分最大
    # 规模：每回候选最多几千 -> 用「按回次推进 + 位置前缀最大值」不可行（候选位置多）
    # 折中：先把每回候选裁到 top-K（K=12），再做带单调约束的 DP（O(32 * K^2)）
    K = 12
    trimmed = {}
    for v in range(1, 33):
        lst = cands.get(v, [])
        if not lst:
            continue
        # 同一 (page,ui) 取最高分
        best = {}
        for p, i, sc, kind in lst:
            key = (p, i)
            if key not in best or sc > best[key][0]:
                best[key] = (sc, kind)
        lst2 = sorted(((p, i, sc, kind) for (p, i), (sc, kind) in best.items()),
                      key=lambda x: -x[2])[:K]
        trimmed[v] = lst2

    # DP：dp[v][j] = 选第 v 回的第 j 个候选时的最大总分
    NEG = -1e9
    dp = {}
    back = {}
    for v in range(1, 33):
        lst = trimmed.get(v, [])
        if not lst:
            continue
        if v == 1:
            dp[v] = [(sc, None) for _, _, sc, _ in lst]
            back[v] = [None] * len(lst)
        else:
            prev_best = dp.get(v - 1, [])
            row, brow = [], []
            for j, (p, i, sc, kind) in enumerate(lst):
                bestval, bestk = NEG, None
                for k2, (pp, ii, ss, kk) in enumerate(trimmed.get(v - 1, [])):
                    if pp < p and prev_best[k2][0] > NEG:
                        val = prev_best[k2][0] + ss
                        if val > bestval:
                            bestval, bestk = val, k2
                row.append((bestval, bestk))
                brow.append(bestk)
            dp[v] = row
            back[v] = brow

    # 回溯
    if 32 not in dp:
        print("DP 无解（某回缺候选）")
        # 打印缺哪回
        for v in range(1, 33):
            if v not in dp:
                print("  缺第%d回候选" % v)
        return

    bestj = max(range(len(dp[32])), key=lambda j: dp[32][j][0])
    total = dp[32][bestj][0]
    seq = {}
    v, j = 32, bestj
    while v >= 1 and j is not None:
        p, i, sc, kind = trimmed[v][j]
        seq[v] = (p, i, sc, kind)
        j = back[v][j]
        v -= 1
    print()
    print("DP 最优总分 %.1f，选中 %d 回" % (total, len(seq)))

    print()
    print("=" * 70)
    print("最终定位（单调递增已保证）")
    print("=" * 70)
    result = {}
    for v in range(1, 33):
        if v not in seq:
            print("  第%2d回: 无解" % v)
            continue
        p, i, sc, kind = seq[v]
        u = flow[[k for k, f in enumerate(flow) if f[0] == p and f[1] == i][0]][2]
        print("  第%2d回 p%04d u[%3d] %-6s %.1f  %s" % (v, p, i, kind, sc, u[:44]))
        result[v] = dict(pno=p, ui=i, unit=u, score=sc, kind=kind)

    # 校验单调性
    ps = [result[v]["pno"] for v in sorted(result)]
    ok = all(ps[i] < ps[i + 1] for i in range(len(ps) - 1))
    print()
    print("页码严格递增:", "是" if ok else "否")
    print("页码序列:", ps)

    json.dump(result, open(OUT, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print()
    print("已写:", OUT)


if __name__ == "__main__":
    main()
