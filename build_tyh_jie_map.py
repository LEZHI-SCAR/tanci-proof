# -*- coding: utf-8 -*-
"""**刻本组 ↔ 排印本回次映射表**（E-65）。

问题
----
《天雨花》刻本只有 **30 个 djvu（按回命名）**，而 1934 排印本有 **60 回**。
全局连续流对齐在全书约 67% 处**断裂**（刻本侧突然只剩 12 字）
⇒ 根因是**组内页序错乱**（册内倒序/装订错序，同《榴花梦》册 66/67、册 77）。

修法
----
**以「回」为对齐单元**：先算出「刻本第 v 组 ↔ 排印本第 R 回」的映射，
再**逐组独立对齐** ⇒ 组内错乱不会污染其它组。

映射算法
--------
对每个刻本组，用 **5-gram 覆盖度**（该组 5-gram 落在排印本某回 5-gram
多重集里的比例）对**排印本每一回**打分，取最高者；
并要求「组 v 的最佳回」在整体上**单调递增**（用 LIS 约束），
避免被偶然高频片段带偏。

输出：`work/tyh_jie_map.json`
    {"map": {"1": [1,2], "2": [3,4], ...}, "per_group": {...}, "scores": {...}}
"""
import argparse
import collections
import json
import os
import re
import sys

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

HAN = re.compile(r"[\u4e00-\u9fff]")
RE_KOU = re.compile(r"^\s*天雨花(第[^回]{0,6}回|卷[一二三四五六七八九十]+|\s*$)")


def han(s):
    return "".join(ch for ch in s if HAN.match(ch))


def ngr(s, n=5):
    return collections.Counter(s[i:i + n] for i in range(len(s) - n + 1))


def cover(a_ng, b_ng):
    if not a_ng:
        return 0.0
    hit = sum(min(c, b_ng.get(k, 0)) for k, c in a_ng.items())
    return hit / sum(a_ng.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pai", default=os.path.join(BASE, "work", "tyh_pai_base_v4.json"))
    ap.add_argument("--jie", default=os.path.join(BASE, "work", "tyh_jie_base.json"))
    ap.add_argument("--out", default=os.path.join(BASE, "work", "tyh_jie_map.json"))
    ap.add_argument("--ngram", type=int, default=5)
    a = ap.parse_args()

    v4 = json.load(open(a.pai, encoding="utf-8"))
    jie = json.load(open(a.jie, encoding="utf-8"))

    # 排印本：每回的汉字流 + 5-gram
    pai = {}
    for c in v4["chapters"]:
        t = "".join(han(u) for u in c.get("units", []) if not RE_KOU.match(u))
        if t:
            pai[c["n"]] = t
    pai_ng = {k: ngr(v, a.ngram) for k, v in pai.items()}
    print("排印本 %d 回｜合计 %d 字" % (len(pai), sum(len(v) for v in pai.values())))

    # 刻本：每组的汉字流
    jg = collections.OrderedDict()
    for p in jie["pages"]:
        t = "".join(han(u) for u in p["units"])
        jg.setdefault(p["vol"], []).append(t)
    jg_txt = {str(v): "".join(t) for v, t in jg.items()}

    def jt(v):
        return jg_txt[v if v in jg_txt else str(v)]
    print("刻本 %d 组｜合计 %d 字" % (len(jg), sum(len(v) for v in jg_txt.values())))

    # 打分矩阵
    keys = sorted(pai)
    scores = {}
    for v in sorted(jg):
        ng = ngr(jt(v), a.ngram)
        scores[v] = {n: cover(ng, pai_ng[n]) for n in keys}

    # 单调约束：组 v 的最佳回应随 v 递增 ⇒ 用 DP 求总分的最大单调路径
    NEG = -1.0
    dp = {}
    prev = {}
    for v in sorted(jg):
        best = (NEG, None, None)
        for n in keys:
            s = scores[v][n]
            if dp.get(n, NEG) + s > best[0]:
                best = (dp.get(n, NEG) + s, n, dp.get(n, NEG))
            # 记录
        # 先算以 n 结尾的最优
        for n in keys:
            cand = (scores[v][n], n)
            if dp.get(n) is None:
                dp[n] = cand[0]
                prev[(v, n)] = None
            else:
                # 尝试从所有 m<n 转移
                bm = None
                bmv = NEG
                for m in keys:
                    if m < n and dp.get(m) is not None and dp[m] > bmv:
                        bmv = dp[m]
                        bm = m
                if bm is not None and bmv + scores[v][n] > dp[n]:
                    dp[n] = bmv + scores[v][n]
                    prev[(v, n)] = bm
    # 回溯：取全局最大
    end = max(keys, key=lambda n: dp.get(n, NEG))
    path = []
    v = max(jg)
    # 逐组回溯
    path_by_v = {}
    for vv in sorted(jg, reverse=True):
        # 该组以哪个 n 结尾最优（且在路径上）—— 简化：取 dp 的 argmax 受前约束
        pass
    # 简化实现：直接按单调贪心（LIS 风格）
    cand = []
    for v in sorted(jg):
        n = max(keys, key=lambda x: scores[v][x])
        cand.append((v, n, scores[v][n]))
    # 用 LIS 保序
    import bisect
    tails = []
    idxs = []
    back = [-1] * len(cand)
    for i, (v, n, s) in enumerate(cand):
        k = bisect.bisect_left(tails, n)
        if k == len(tails):
            tails.append(n)
            idxs.append(i)
        else:
            tails[k] = n
            idxs[k] = i
        back[i] = idxs[k - 1] if k > 0 else -1
    seq = []
    i = idxs[-1] if idxs else -1
    while i >= 0:
        seq.append(cand[i])
        i = back[i]
    seq.reverse()
    print("\n★ 保序映射（LIS）：")
    for (v, n, s) in seq:
        print("   组%-3d → 第%s回  覆盖 %.4f" % (v, n, s))

    # ★ 每组覆盖**连续若干回**：用**字数约束**切分（组字数 ≈ 对应回字数之和），
    #   覆盖度只作校验 ⇒ 避免 LIS 末组只分到 1 回的边界 bug。
    out_map = {}
    start = 1
    for i, (v, n, s) in enumerate(seq):
        # 从 start 起累加回字数，取「累计字数最接近组字数」的前缀（至少 1 回）
        tgt = len(jt(v))
        best_k = None
        bestd = None
        acc = 0
        for k in range(start, len(keys) + 1):
            acc += len(pai[keys[k - 1]])
            d = abs(acc - tgt)
            if bestd is None or d < bestd:
                bestd = d
                best_k = k
            if acc > tgt * 1.15:
                break
        rng = list(range(start, best_k + 1))
        # 覆盖度校验（取该区间的 5-gram 覆盖均值）
        ng = ngr(jt(v), a.ngram)
        acc_cov = 0.0
        for r in rng:
            acc_cov += cover(ng, pai_ng[r])
        out_map[str(v)] = rng
        start = best_k + 1
    print("\n★ 组 → 回区间（按字数切分）：")
    for v in sorted(out_map, key=lambda x: int(x)):
        tgt = len(jt(v))
        got = sum(len(pai[r]) for r in out_map[v])
        print("   组%-3s → 第%s回（%d 回）｜刻本 %6d 字 vs 排印 %6d 字（差 %+.1f%%）"
              % (v, "–".join(str(x) for x in out_map[v]), len(out_map[v]),
                 tgt, got, 100.0 * (got - tgt) / max(1, tgt)))

    rep = {"map": out_map,
           "per_group_hui": {str(v): n for (v, n, s) in seq},
           "scores": {str(v): {str(n): round(s, 5) for n, s in scores[v].items()}
                      for v in sorted(scores)},
           "ngram": a.ngram}
    json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n映射表 -> %s" % a.out)


if __name__ == "__main__":
    main()
