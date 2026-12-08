# -*- coding: utf-8 -*-
"""版心逐页回号序列 -> 回界判定（全书自动化）。

原理
----
版心鱼尾是**半叶级**真值，一栏版心 = 一个半叶。同一页的所有版心栏
（通常 2 个：上鱼尾 + 下鱼尾）应属同一回。取该页所有可解析版心栏回号的
**中位数/众数**作为该页的回号。

然后：回界 = 页回号序列的上升跃变处（回号从 N 变 N+1）。
最后把 32 回的跃变点与《全文整理》首联定位结果交叉验证。
"""
import os, sys, json, re, collections
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from search_couplet import index
from scan_banxin2 import parse_hui, RE_SHU

IDX = index()


def page_hui_map(width=470):
    """-> {page: [回号候选, ...]}（含书名款但无回号的栏，单独标记）"""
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
            v = parse_hui(t)
            if v:
                vs.append((min(v), max(v), t))
            elif RE_SHU.search(t):
                vs.append((None, None, t))
        if vs:
            out[p] = vs
    return out


def page_seq(phm):
    """-> {page: 回号}（取该页版心回号候选的众数）"""
    seq = {}
    for p, vs in phm.items():
        nums = [v[0] for v in vs if v[0] is not None]
        if not nums:
            continue
        cnt = collections.Counter(nums)
        # 优先取出现最多者；并列时取最大（版心常 OCR 丢字导致候选偏小）
        best = max(cnt.items(), key=lambda kv: (kv[1], kv[0]))
        seq[p] = best[0]
    return seq


def jumps(seq):
    """回界列表：[(页, 前回, 本回)]，仅取上升跃变。"""
    ps = sorted(seq)
    out = []
    prev = None
    for p in ps:
        v = seq[p]
        if prev is not None and v > prev:
            out.append((p, prev, v))
        prev = v
    return out


if __name__ == "__main__":
    phm = page_hui_map()
    seq = page_seq(phm)
    print("有版心回号的页: %d" % len(seq))
    print()
    print("=== 上升跃变（候选回界）===")
    for p, a, b in jumps(seq):
        print("  p%-5d %2d -> %2d" % (p, a, b))

    # 与《全文整理》首联定位结果交叉
    print()
    print("=== 与首联定位交叉 ===")
    vf = os.path.join(BASE, "work", "verify_couplet_scan.json")
    couplet = {}
    if os.path.exists(vf):
        d = json.load(open(vf, encoding="utf-8"))
        for v, r in d.items():
            if r.get("page"):
                couplet[int(v)] = r["page"]
    print("首联定位可用回数: %d" % len(couplet))

    jp = {b: p for p, a, b in jumps(seq)}
    print("%-5s %-10s %-10s %s" % ("回", "版心跃变页", "首联定位页", "判定"))
    for v in range(1, 33):
        a = jp.get(v)
        b = couplet.get(v)
        if a and b:
            d = abs(a - b)
            st = "一致" if d <= 2 else ("接近(%d)" % d)
        elif a:
            st = "仅版心"
        elif b:
            st = "仅首联"
        else:
            st = "无"
        print("%-5d %-10s %-10s %s" % (v, a or "-", b or "-", st))

    json.dump({"page_seq": {str(k): v for k, v in seq.items()},
               "jumps": [[p, a, b] for p, a, b in jumps(seq)]},
              open(os.path.join(BASE, "work", "banxin_seq.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n-> work/banxin_seq.json")
