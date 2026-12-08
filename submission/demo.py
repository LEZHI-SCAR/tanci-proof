#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
明清弹词刻本智能校对 · 核心算法演示（自包含，复制本目录即可运行）

三个算法各自独立、可直接复现：
  1. LCS 相似度      —— 保序、不重复计数、容忍 OCR 丢字的行/韵句比对
  2. OCR 竖排列序    —— x 聚类分栏 + 栏内 y 升序，纠正扫描行序
  3. 源文级联校验    —— 回到源文独立验证上下句配对，抓出跨行错配

运行
----
    python demo.py

依赖
----
    numpy（仅算法 1、2 需要；算法 3 只用标准库）

预期
----
    全部演示通过，末行打印「ALL DEMOS PASSED」。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np

import lhm_sim2
import ocr_reorder
import couplet_source_check as csc


def sep(title):
    print("\n" + "=" * 64)
    print(title)
    print("=" * 64)


# ---------------------------------------------------------------- 1. LCS
def demo_lcs():
    sep("1. LCS 相似度（保序 + 不重复计数 + 容忍丢字）")

    def encode(s):
        return np.array([ord(c) for c in s] + [-1] * (7 - len(s)), dtype=np.int64)

    # 三组：(行, 韵句, 期望是否判高分)
    cases = [
        ("查询娇女法回", "查询娇女法场回", 1.0),   # 多一字，LCS 满分
        ("试探又才式真", "试探文才武略真", None),   # 部分相同
        ("姐笑言", "笑言姐姐莫生嗔", None),         # 乱序 classic，旧口径会误判
    ]
    for row, verse, expect in cases:
        VB = encode(row)[None, :]
        TB = encode(verse)[None, :]
        lv = np.array([len(row)], dtype=np.int32)
        lt = np.array([len(verse)], dtype=np.int32)
        s = float(lhm_sim2.sim_block_lcs(VB, TB, lv, lt, den_mode="min")[0, 0])
        tag = ""
        if expect is not None:
            assert abs(s - expect) < 1e-6, (row, verse, s, expect)
            tag = "  <- 期望 %.3f ✓" % expect
        print("  %-8s vs %-12s  LCS=%.3f%s" % (row, verse, s, tag))

    # 关键断言：乱序句 LCS 不应满分（这正是旧「位置带」口径被证伪的地方）
    VB = encode("姐笑言")[None, :]
    TB = encode("笑言姐姐莫生嗔")[None, :]
    s = lhm_sim2.sim_block_lcs(
        VB, TB, np.array([3], dtype=np.int32),
        np.array([7], dtype=np.int32), den_mode="min")[0, 0]
    assert s < 1.0, "乱序句不应判满分"
    print("  ✓ 乱序不满分（旧位置带口径此处误判 1.000）")


# ------------------------------------------------------------ 2. OCR 列序
def _box(cx, cy, label):
    """构造一个 30x30 的框，中心在 (cx, cy)，携带 label 供排序后核对。"""
    w = h = 30
    pts = ((cx - w / 2, cy - h / 2), (cx + w / 2, cy - h / 2),
           (cx + w / 2, cy + h / 2), (cx - w / 2, cy + h / 2))
    return (pts, label)


def demo_reorder():
    sep("2. OCR 竖排列序（右→左分栏，栏内上→下）")

    # 右栏 x=200：上「一」下「二」；左栏 x=100：上「三」下「四」。
    # 正确阅读序：一 → 二 → 三 → 四
    boxes = [
        _box(100, 150, "四"),  # 左栏下
        _box(200, 100, "一"),  # 右栏上
        _box(100, 100, "三"),  # 左栏上
        _box(200, 150, "二"),  # 右栏下
    ]
    old = [b[1] for b in ocr_reorder.reorder_old(boxes)]
    new = [b[1] for b in ocr_reorder.reorder_cluster(boxes, tol=40.0)]
    print("  旧规则 (-cx,-cy)  :", "".join(old))
    print("  新规则 (x聚类+y升):", "".join(new))
    assert "".join(new) == "一二三四", new
    print("  ✓ 列序正确（一→二→三→四）")


# -------------------------------------------------------- 3. 源文级联校验
def demo_couplet_check():
    sep("3. 源文级联校验（回到源文独立复核上下句）")

    raw = open(os.path.join(HERE, "sample_source.txt"), encoding="utf-8").read()

    # 正确联：line 2 上句在前、下句在后、同一行
    good = [{"id": "g1", "line": 2, "up": "小姐笑言姐姐好", "down": "姐姐回言妹妹安"}]
    ok1, st1, _ = csc.verify_couplets(raw, good)
    print("  正确联  -> ok=%s, stats=%s" % (ok1, st1))
    assert ok1 == 1, st1

    # 错误联：上下句来自不同行（跨行错配）—— 产物「内部自洽」也照样能抓出来
    bad = [{"id": "b1", "line": 2, "up": "小姐笑言姐姐好", "down": "含笑上前呼贵客"}]
    ok2, st2, ex2 = csc.verify_couplets(raw, bad)
    print("  跨行错配 -> ok=%s, stats=%s" % (ok2, st2))
    assert ok2 == 0 and st2["cross_line"] == 1, (st2, ex2)
    assert ex2 and ex2[0][0] == "下句不在该行（跨行错配）", ex2
    print("  ✓ 正确联通过、跨行错配被抓出")


def main():
    print("明清弹词刻本智能校对 · 核心算法演示")
    demo_lcs()
    demo_reorder()
    demo_couplet_check()
    sep("结果")
    print("ALL DEMOS PASSED")


if __name__ == "__main__":
    main()
