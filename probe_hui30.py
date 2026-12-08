# -*- coding: utf-8 -*-
"""回30 首联定位：交叉扫描本目录页 / 《全文整理》目录区 / 联句表 三源。

已知三方说法：
  扫描本目录 p11 c15 : '第三十回二獅明陰消風孽荷號恩職主華村'
  《全文整理》目录区   : '亡狮吼消夙孽荷恩職主材'      （简体，讹字更多）
  联句表（历史成品）   : '金榜題名望不難菴今歲春關逢大比'
三者是同一副联句的不同 OCR/转写吗？本脚本用滑动窗口逐字比对验证。
"""
import os, sys, difflib
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from search_couplet import index

IDX = index()
ROWS = IDX["all"]

CANDS = {
    "扫描本目录": "第三十回二獅明陰消風孽荷號恩職主華村",
    "全文整理目录": "亡狮吼消夙孽荷恩職主材",
    "联句表": "金榜題名望不難菴今歲春關逢大比",
}


def best_window(target, page_filter=None, topn=5):
    """在所有栏文本里滑动窗口找最相似片段。"""
    tg = target
    n = len(tg)
    out = []
    for p, t, x0, x1 in ROWS:
        if page_filter and p not in page_filter:
            continue
        if len(t) < 6:
            continue
        best = (0.0, 0)
        for i in range(0, max(1, len(t) - n + 1)):
            seg = t[i:i + n]
            s = difflib.SequenceMatcher(None, tg, seg).ratio()
            if s > best[0]:
                best = (s, i)
        if best[0] >= 0.55:
            out.append((best[0], p, t[best[1]:best[1] + n], t))
    out.sort(key=lambda r: -r[0])
    return out[:topn]


if __name__ == "__main__":
    print("=== 全库滑动窗口检索 ===")
    for name, tg in CANDS.items():
        print("\n>>> %s : %s" % (name, tg))
        for s, p, seg, full in best_window(tg):
            print("   sim=%.3f p%-5d %r" % (s, p, seg))

    print("\n=== 仅正文（排除 p10/p11 目录页与 p1-11 前言）===")
    for name, tg in CANDS.items():
        print("\n>>> %s" % name)
        for s, p, seg, full in best_window(tg, page_filter=set(range(12, 1320))):
            print("   sim=%.3f p%-5d %r" % (s, p, seg))
