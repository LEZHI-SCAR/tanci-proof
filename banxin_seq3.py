# -*- coding: utf-8 -*-
"""版心逐页回号序列 v3 —— 中位数抗离群 + 相邻页平滑。

v2 的两个问题
-------------
1. `RE_TAIL` 取「末段 X回」，但像 `遼儀華生花捲四第於是回` 这类，
   末段是「第於是」-> 於=十, 是=八 -> 十八 = 18 ✓（需补「是」-> 八）
2. 一栏可能 OCR 多字（如 `禁11十北回`），候选集合会发散；
   取 min() 会得到 10 这种荒谬值。改用**中位数**更抗离群。

另外，版心序列有个强先验：**回号在全书单调不减**。
用这个先验做动态规划平滑，比逐页独立取值稳得多。
"""
import os, sys, json, collections
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from search_couplet import index
from banxin_parse import parse_banxin

IDX = index()
MAXHUI = 32


def raw_cands(width=470):
    """-> {page: [候选集合, ...]}"""
    out = {}
    for p in range(1, 1320):
        cols = IDX["pages"].get(str(p))
        if not cols:
            continue
        vs = []
        for c in cols:
            if c["x1"] - c["x0"] > width:
                continue
            cs = parse_banxin(c["t"])
            if cs:
                vs.append(cs)
        if vs:
            out[p] = vs
    return out


def median_val(sets):
    """所有候选的并集中位数（抗离群）。"""
    uni = set().union(*sets) if sets else set()
    if not uni:
        return None
    return sorted(uni)[len(uni) // 2]


def dp_smooth(raw, maxhui=MAXHUI):
    """单调 DP 平滑：seq[p] 单调不减，且尽量贴近观测值。

    代价：观测页 |obs - dp| 之和（未观测页代价 0）+ 跳变惩罚。
    """
    pages = sorted(raw)
    idx = {p: i for i, p in enumerate(pages)}
    obs = [median_val(raw[p]) for p in pages]
    n = len(pages)
    INF = float("inf")
    # dp[i][v] = 前 i 页结束于 v 的最小代价
    dp = [[INF] * (maxhui + 1) for _ in range(n + 1)]
    bt = [[0] * (maxhui + 1) for _ in range(n + 1)]
    dp[0][0] = 0
    for i in range(1, n + 1):
        o = obs[i - 1]
        for v in range(0, maxhui + 1):
            best, arg = INF, 0
            for u in range(0, v + 1):     # 单调：u <= v
                if dp[i - 1][u] == INF:
                    continue
                c = dp[i - 1][u]
                if o is not None:
                    c += abs(o - v)
                    if u != v:
                        c += 2.0            # 跳变惩罚
                if c < best:
                    best, arg = c, u
            dp[i][v] = best
            bt[i][v] = arg
    v = min(range(maxhui + 1), key=lambda x: dp[n][x])
    out = []
    for i in range(n, 0, -1):
        out.append(v)
        v = bt[i][v]
    out.reverse()
    return {pages[i]: out[i] for i in range(n)}, obs


if __name__ == "__main__":
    raw = raw_cands()
    seq, obs = dp_smooth(raw)
    print("有版心候选的页: %d" % len(raw))
    print()
    print("=== 平滑后回号序列（仅显示变化点）===")
    prev = None
    for p in sorted(seq):
        v = seq[p]
        if v != prev:
            print("  p%-5d -> 回%d   (观测=%s)" % (p, v, obs[sorted(raw).index(p)]))
            prev = v
    print()
    # 回界：seq[p] = N 且 seq[p-1] < N 的页
    print("=== 回界（首次出现该回号的页）===")
    starts = {}
    for p in sorted(seq):
        if p not in starts:
            starts.setdefault(seq[p], p)
    for h in range(1, MAXHUI + 1):
        print("  回%-3d 起始页 %s" % (h, starts.get(h, "-")))
    json.dump({"seq": {str(k): v for k, v in seq.items()},
               "obs": {str(p): obs[i] for i, p in enumerate(sorted(raw))},
               "starts": {str(k): v for k, v in starts.items()}},
              open(os.path.join(BASE, "work", "banxin_seq3.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n-> work/banxin_seq3.json")
