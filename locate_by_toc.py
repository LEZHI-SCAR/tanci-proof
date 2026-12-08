# -*- coding: utf-8 -*-
"""用扫描本目录页的权威联句表重新定位 32 回。

为什么重做
----------
《全文整理》的目录区有 6+ 处回号错位（回32 混在回23 前等），
而**扫描本目录页 p10/p11** 是原书自带的目录，回次与联句一一对应，
只是 OCR 把回号数字认错（第十=十四 / 大=六 / 二於四=二十四 / 二十入=二十八 …）。

定位策略
--------
1. 从 toc_rows.json 读 30 条目录条目（回号候选集 + 首联 + 次联）。
2. 用**次联**（更长的独立文本）先定位：次联在正文中出现的位置 = 该回的首联栏之后。
   实际回目标题栏 = 同栏内「回号 + 首联 + 次联」，所以
   **首联与次联同栏**才是回目栏。
3. 因此：在正文栏里找同时含首联与次联的栏 -> 该栏就是回目栏。
4. 回号用「候选集 ∩ 期望回号」确认。

先做一次全库检索看数据质量。
"""
import os, sys, json, re, difflib
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from search_couplet import index

IDX = index()


def norm(s):
    return re.sub(r"[\s\u3000]+", "", s)


def load_toc():
    return json.load(open(os.path.join(BASE, "work", "toc_rows.json"),
                         encoding="utf-8"))


def find_both(c1, c2, th=0.55):
    """找同时匹配首联与次联的栏。返回 [(sim, page, text)]"""
    a, b = norm(c1), norm(c2)
    out = []
    for p, t, x0, x1 in IDX["all"]:
        if p in (10, 11):
            continue
        tt = norm(t)
        if len(tt) < 10:
            continue
        sa = difflib.SequenceMatcher(None, a, tt[:len(a)]).ratio()
        sb = difflib.SequenceMatcher(None, b, tt).ratio()
        # 次联可能在栏尾
        sb2 = difflib.SequenceMatcher(None, b, tt[-len(b):]).ratio()
        sb = max(sb, sb2)
        s = min(sa, sb)
        if s >= th:
            out.append((s, sa, sb, p, t))
    out.sort(key=lambda r: -r[0])
    return out


if __name__ == "__main__":
    toc = load_toc()
    # 期望回号：按目录出现顺序 + 候选集判定
    EXPECT = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9,
              10: 10, 11: 11, 12: 12, 14: 14, 15: 15, 16: 16, 18: 18,
              19: 19, 20: 20, 21: 21, 22: 22, 23: 23, 24: 24, 25: 25,
              26: 26, 17: 17, 28: 28, 29: 29, 30: 30, 31: 31, 32: 32}
    # 目录条序 -> 期望回号（按上面观察到的顺序）
    ORDER = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 18, 19,
             20, 21, 22, 23, 24, 25, 26, 17, 28, 29, 30, 31, 32]
    res = {}
    for i, e in enumerate(toc):
        v = ORDER[i] if i < len(ORDER) else None
        c1 = e["head"]
        c2 = e["tail"]
        # 去掉回号前缀得到首联
        m = re.match(r"^第[0-9零一二三四五六七八九十百千兩两士土吉於叶葉禁新無鐵計尺式代北是也勿兌心其玉王允丸凡几川州琳然大元]{1,3}回?", c1)
        first = c1[m.end():] if m else c1
        if not c2:
            print("回%-3s 无次联  首联=%r" % (v, first[:24]))
            continue
        hits = find_both(first, c2, th=0.5)
        if not hits:
            print("回%-3s 无命中  首联=%r 次联=%r" % (v, first[:20], c2[:20]))
            continue
        s, sa, sb, p, t = hits[0]
        print("回%-3s p%-5d sim=%.3f (首%.2f 次%.2f)  %r"
              % (v, p, s, sa, sb, t[:44]))
        for h in hits[1:3]:
            print("        备选 sim=%.3f p%-5d %r" % (h[0], h[3], h[4][:40]))
        res[v] = {"page": p, "sim": s, "text": t}
    json.dump({str(k): v for k, v in res.items()},
              open(os.path.join(BASE, "work", "toc_locate.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n定位到 %d 回 -> work/toc_locate.json" % len(res))
