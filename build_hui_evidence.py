# -*- coding: utf-8 -*-
"""最终 32 回定位：栏级首联 + 版心跃变 + 《全文整理》三源合议。

证据优先级（从强到弱）
--------------------
E1  栏目首联精确命中，且命中栏以「回号+首联」开头 —— 最强
E2  版心跃变页（版心回号从 N 变 N+1 的那一页）—— 强，逐页真值
E3  《全文整理》目录区首联 —— 中（目录与正文偶有错位）
E4  历史 CONFIRMED_COL —— 弱（栏级证据）

合成规则
--------
1. 对每回，取首联检索候选集（排除目录页 p10/p11）。
2. 若某候选栏的**前 6 字**可解析出回号且等于本回 -> E1 命中。
3. 版心跃变页 -> E2。
4. 两者一致 -> 直接采纳；不一致 -> 以 E1 为准并记录 E2 页供核对。
5. 都不��� -> 退到 E3/E4。
"""
import os, sys, json, re, difflib, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from search_couplet import index
from verify_couplets_all import (parse_full, strict_cn_to_int, cn_candidates,
                                 norm, find_couplet)
from banxin_parse import parse_banxin

IDX = index()


def banxin_jumps():
    """-> {回号: 跃变页}（版心回号上升处）"""
    seq = {}
    for p in range(1, 1320):
        cols = IDX["pages"].get(str(p))
        if not cols:
            continue
        vs = []
        for c in cols:
            if c["x1"] - c["x0"] > 470:
                continue
            cs = parse_banxin(c["t"])
            if cs:
                vs.append(cs)
        if not vs:
            continue
        inter = set.intersection(*vs)
        if inter:
            seq[p] = min(inter)
        else:
            cnt = collections.Counter()
            for s in vs:
                if len(s) == 1:
                    cnt[next(iter(s))] += 2
                else:
                    for v in s:
                        cnt[v] += 1
            if cnt:
                seq[p] = cnt.most_common(1)[0][0]
    jumps = {}
    prev = None
    for p in sorted(seq):
        v = seq[p]
        if prev is not None and v > prev and v not in jumps:
            jumps[v] = p
        prev = v
    return jumps, seq


def main():
    info = parse_full()
    jp, seq = banxin_jumps()
    print("版心跃变表:", {k: v for k, v in sorted(jp.items())})
    print()

    out = {}
    for v in range(1, 33):
        d = info.get(v)
        c1 = (d or {}).get("c1", "")
        e1_page = None
        e1_text = None
        e1_sim = 0.0
        if c1:
            hits = find_couplet(c1, topn=6)
            for s, p, t, x0 in hits:
                m = re.match(r"^第([0-9一二三四五六七八九十百零两]{1,4})回", t)
                if not m:
                    continue
                cands = cn_candidates(m.group(1))
                if v in cands:
                    e1_page, e1_text, e1_sim = p, t, s
                    break
        e2 = jp.get(v)
        if e1_page and e2:
            state = "E1=E2" if abs(e1_page - e2) <= 2 else "E1!=E2(%d)" % (e1_page - e2)
        elif e1_page:
            state = "仅E1"
        elif e2:
            state = "仅E2"
        else:
            state = "无"
        out[v] = {"e1_page": e1_page, "e1_text": e1_text, "e1_sim": e1_sim,
                  "e2_page": e2, "state": state}
        print("回%-3d %-12s E1=%-7s E2=%-7s  %s"
              % (v, state, e1_page or "-", e2 or "-",
                 (e1_text or "")[:40]))

    json.dump({str(k): v for k, v in out.items()},
              open(os.path.join(BASE, "work", "hui_final_evidence.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n-> work/hui_final_evidence.json")


if __name__ == "__main__":
    main()
