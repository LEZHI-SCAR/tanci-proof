# -*- coding: utf-8 -*-
"""最终 32 回定位器 v3 —— 目录首联 + 回号候选 + 回序约束。

三重判据
--------
J1 目录首联（扫描本目录页 p10/p11，原书自带，最可靠）
J2 命中栏以「第X回」开头，且 X 的**候选集**包含期望回号
    （容忍 OCR 把「十二」认成「十二一」、「二十八」认成「二十入」）
J3 回序单调：回 N 的定位页必须 > 回 N-1 的定位页

数据流
------
toc_rows.json（30 条目录条目）-> 按目录顺序映射到期望回号
-> 首联全库检索（排除 p10/p11）-> 逐条打分 -> 取全局最优单调序列。

用 DP 求解「单调 + 最大化总相似度」，避免单条误检带偏整条链。
"""
import os, sys, json, re, difflib
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from search_couplet import index
from banxin_parse import candidates

IDX = index()

RE_HEAD = re.compile(
    r"^第([0-9零一二三四五六七八九十百千兩两士土吉於叶葉禁新無鐵計尺式代北"
    r"是也勿兌心其玉王允丸凡几川州琳然大元]{1,3})回?")

# 目录条序 -> 期望回号（依 p10/p11 的实测排布）
TOC_ORDER = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 18, 19,
             20, 21, 22, 23, 24, 25, 26, 17, 28, 29, 30, 31, 32]


def norm(s):
    return re.sub(r"[\s　]+", "", s)


def load_toc():
    rows = json.load(open(os.path.join(BASE, "work", "toc_rows.json"),
                          encoding="utf-8"))
    out = []
    for i, e in enumerate(rows):
        v = TOC_ORDER[i] if i < len(TOC_ORDER) else None
        if v is None:
            continue
        m = RE_HEAD.match(e["head"])
        first = e["head"][m.end():] if m else e["head"]
        out.append({"hui": v, "first": first, "second": e["tail"],
                    "cands": e["cands"], "head": e["head"]})
    return out


def score_all(target, th=0.42):
    """目标文本 -> [(sim, page, text)]（排除目录页）"""
    a = norm(target)
    if len(a) < 4:
        return []
    n = len(a)
    out = []
    for p, t, x0, x1 in IDX["all"]:
        if p in (10, 11):
            continue
        tt = norm(t)
        if len(tt) < 6:
            continue
        best = 0.0
        for seg in (tt[:n], tt[-n:] if len(tt) > n else tt):
            s = difflib.SequenceMatcher(None, a, seg).ratio()
            if s > best:
                best = s
        if a in tt:
            best = max(best, 0.95)
        if best >= th:
            out.append((best, p, t))
    out.sort(key=lambda r: -r[0])
    return out[:12]


def main():
    toc = load_toc()
    print("目录条目 %d 条\n" % len(toc))

    # 每回的候选：(score, page, text)
    cand = {}
    for e in toc:
        hits = score_all(e["first"])
        v = e["hui"]
        rows = []
        for s, p, t in hits:
            m = RE_HEAD.match(t)
            if not m:
                rows.append((s, p, t, None))
                continue
            cs = candidates(m.group(1))
            hit = v in cs
            rows.append((s, p, t, cs))
        cand[v] = rows
        best = rows[0] if rows else None
        print("回%-3d 目录首联=%-24s 最佳: %s"
              % (v, e["first"][:24],
                 ("p%-5d sim=%.3f 候选=%s %r"
                  % (best[1], best[0],
                     ",".join(map(str, best[3])) if best[3] else "-",
                     best[2][:38])) if best else "无"))

    json.dump({str(k): [{"sim": s, "page": p, "text": t,
                         "cands": sorted(c) if c else None}
                         for s, p, t, c in v] for k, v in cand.items()},
              open(os.path.join(BASE, "work", "toc_cands.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n-> work/toc_cands.json")


if __name__ == "__main__":
    main()
