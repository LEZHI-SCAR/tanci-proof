# -*- coding: utf-8 -*-
"""版心逐页回号序列 v2 —— 以窄栏末段「X回」为鱼尾回次。

与 v1 的差别
-----------
v1 用 `第..回` 正则 + 页众数，导致：
  * `笨三十回`、`川十回` 这类**无「第」字**的鱼尾被漏（正是回30 的关键页）；
  * 一栏鱼尾里「書名款+捲次+回次」被整体当一个数字串，解析失真。

v2 改为：窄栏文本**末段**的「X回」才是回次；取该页所有鱼尾栏回号的
**交集**（上下鱼尾应一致），无交集则取并集。
"""
import os, sys, json, collections
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from search_couplet import index
from banxin_parse import parse_banxin

IDX = index()


def collect(width=470):
    """-> {page: [(cand_set, raw_text), ...]}"""
    out = {}
    for p in range(1, 1320):
        cols = IDX["pages"].get(str(p))
        if not cols:
            continue
        vs = []
        for c in cols:
            w = c["x1"] - c["x0"]
            if w > width:
                continue
            t = c["t"]
            if not t:
                continue
            cs = parse_banxin(t)
            if cs:
                vs.append((cs, t))
        if vs:
            out[p] = vs
    return out


def page_seq(col):
    """-> {page: 回号}"""
    seq = {}
    for p, vs in col.items():
        sets = [s for s, _ in vs]
        inter = set.intersection(*sets) if sets else set()
        if inter:
            seq[p] = min(inter)
        else:
            uni = set().union(*sets)
            if uni:
                # 并集时取各栏的共同值（若某栏只有一个候选就以它为准）
                cnt = collections.Counter()
                for s in sets:
                    if len(s) == 1:
                        cnt[next(iter(s))] += 2
                    else:
                        for v in s:
                            cnt[v] += 1
                seq[p] = cnt.most_common(1)[0][0]
    return seq


if __name__ == "__main__":
    col = collect()
    seq = page_seq(col)
    print("有鱼尾回号的页: %d / %d" % (len(seq), len(col)))
    # 打印关键区段
    for p in sorted(seq):
        if p < 1000:
            continue
        raws = [t for _, t in col[p]]
        print("p%-5d 回=%-3d %s" % (p, seq[p], " | ".join(r[:26] for r in raws)))
    json.dump({str(k): v for k, v in seq.items()},
              open(os.path.join(BASE, "work", "banxin_seq2.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print("-> work/banxin_seq2.json")
