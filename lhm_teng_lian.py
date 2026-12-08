# -*- coding: utf-8 -*-
"""《榴花梦》誊印影印本 ↔ 晋江人工精校本：**联级**对照。

决定性结构发现（本轮）
--------------------
晋江版（人工精校，简体）的真实排版是：

    　　朔风凛冽暮冬天，长夜严寒转未眠。冷月半轮窥绣户，残檠一盏射帘前。

即**一行 = 一联 = 4 句 × 7 字 = 28 字**，行内标点「，。。」交替，
句末「。」收联。实测：逗号 238,790 个，其中 232,956 个落在
「距上一个逗号 14 字」处（即两个 7 字句 = 一联）。

誊印影印本（竖排，每行 = 原书一竖列）的对应形态是：

     朔風漂刚暮冬天 | 长夜寒尊未眠 | 冷月半輪窥户 | 自僻弱質難酬應

**同一联的 4 句，各占一竖列** —— 所以誊印本的一「联」= 4 个连续列，
而不是列数固定。

由此得到成品的关键结构：
  * 誊印本连续列 -> 每 4 列拼成一联（28 字）；
  * 联内第 1、3 句用「，」，第 2、4 句用「。」；
  * 若列数不是 4 的倍数，说明有列被 OCR 切开/粘连，
    需要用「与晋江版的字符对照」来定位真正的联边界。

本脚本
------
1. 读誊印本（连续列）与晋江版（带标点的联行）；
2. 建立字符级锚点链，把誊印本流映射到晋江版流；
3. 从晋江版取**联边界**（每行 = 一联），投影到誊印本流上；
4. 输出 `work/lhm_teng_lian.json`：{段号: {teng_联起: [列起,列止], 联文本}}

先用**局部**验证可行性（全量对齐另说）。
"""
import os
import re
import sys
import json
import glob
import argparse
import collections

import opencc

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"
TENG_DIR = os.path.join(NEWBOOK, "榴花梦-李桂玉", "誊印全本")
JJ_DIR = os.path.join(NEWBOOK, "榴花梦晋江版")

HAN = re.compile(r"[一-鿿]")
_t2s = opencc.OpenCC("t2s")
# 晋江版一联 = 一行；行内可能有全角空格缩进
LIAN_LINE = re.compile(r"^[\s　]*(.{4,}?)[。？]$", re.M)


def han(s):
    return "".join(HAN.findall(s))


def simp(s):
    return _t2s.convert(han(s))


def load_teng_cols():
    """-> (列文本列表(简体), 每列所属册)"""
    d = json.load(open(os.path.join(BASE, "work", "lhm_teng_base.json"),
                       encoding="utf-8"))
    cols, files = [], []
    cur = None
    for pg in d["pages"]:
        if pg["f"] != cur:
            cur = pg["f"]
            files.append(cur)
        for t, k in zip(pg["u"], pg["k"]):
            if k == "t":
                cols.append(simp(t))
    return cols, files


def load_jj_lians():
    """-> [(联文本, 原行号)]，联文本 = 去标点的汉字串（已是简体）"""
    fs = sorted(glob.glob(os.path.join(JJ_DIR, "*.txt")),
                key=lambda p: (len(os.path.basename(p)), os.path.basename(p)))
    lians = []
    for p in fs:
        raw = open(p, encoding="utf-8", errors="replace").read()
        for ln in raw.split("\n"):
            s = ln.strip().replace("　", "")
            if not s:
                continue
            if not s[-1] in "。？":
                continue
            h = han(s)
            if len(h) < 8:
                continue
            lians.append(h)
    return lians


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", type=int, default=40)
    ap.add_argument("--show", type=int, default=6)
    args = ap.parse_args()

    cols, files = load_teng_cols()
    print("誊印本列数 %d（%d 册）" % (len(cols), len(files)))
    teng = "".join(cols)
    print("誊印本连续流 %d 字" % len(teng))

    lians = load_jj_lians()
    jj = "".join(lians)
    print("晋江版联数 %d，总字 %d" % (len(lians), len(jj)))
    lens = collections.Counter(len(l) for l in lians)
    print("联长分布 top8: %s" % lens.most_common(8))
    n28 = sum(1 for l in lians if l == 28)
    print("28 字联（4×7）占比: %.1f%%" % (100.0 * n28 / max(1, len(lians))))

    # 探针：誊印本流里取片段，在晋江版联流里找
    print("\n=== 探针测试 ===")
    hit = 0
    tot = 0
    step = 3000
    for off in range(0, min(len(teng), 60000), step):
        pr = teng[off:off + args.probe]
        if len(pr) < args.probe:
            break
        tot += 1
        if pr in jj:
            hit += 1
            if hit <= args.show:
                i = jj.find(pr)
                print("  誊印本@%d -> 晋江@%d" % (off, i))
                print("    誊印: %s" % teng[off:off + 30])
                print("    晋江: %s" % jj[max(0, i - 20):i + 40])
    print("  %d 字探针命中 %d/%d" % (args.probe, hit, tot))

    # 更短探针
    for pl in (24, 16, 12, 10, 8):
        h = 0
        t = 0
        for off in range(0, min(len(teng), 40000), 2000):
            pr = teng[off:off + pl]
            if len(pr) < pl:
                break
            t += 1
            if pr in jj:
                h += 1
        print("  %2d 字探针命中 %d/%d" % (pl, h, t))


if __name__ == "__main__":
    main()
