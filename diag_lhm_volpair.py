# -*- coding: utf-8 -*-
"""卷号映射校验：誊印册首「第X卷」↔ 1998「第X卷」韵句。

发现（diag_lhm_markdrag.py）：
    誊印「第贰拾玖卷」 ↔ 1998「第二八卷」
    誊印「第叁拾叁卷」 ↔ 1998「第三二卷」
    誊印「第叁拾伍巷」 ↔ 1998「第三十四卷」
  → 誊印卷号 = 1998 卷号 + 1（恒定）。

用途：这是一个**独立于 DP 的绝对位置校验**。
若能把两侧卷号配对，就能得到 180 个「行号 → 韵句号」硬锚点，
用来检验 DP 对齐是否有系统漂移。

本脚本：解析卷号、配对、输出 (誊印行号, 1998韵句号, 当前DP对齐结果) 对照表。
"""
import os
import re
import sys
import json
import collections

import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_dp import load_rows
from lhm_align_line import load_v98_verses

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_page")

CN = {"零": 0, "〇": 0, "一": 1, "壹": 1, "二": 2, "貳": 2, "贰": 2, "两": 2, "兩": 2,
      "三": 3, "叁": 3, "參": 3, "四": 4, "肆": 4, "五": 5, "伍": 5, "六": 6, "陆": 6,
      "七": 7, "柒": 7, "八": 8, "捌": 8, "九": 9, "玖": 9}
UNIT = {"十": 10, "拾": 10, "百": 100, "佰": 100, "千": 1000, "仟": 1000,
        "廿": 20, "卅": 30}


def cn2num(s):
    """汉字数字 → 整数。支持 '二一六'=216、'一四'=14、'三十'=30、'壹百叁拾叁'=133。"""
    if not s:
        return None
    if all(c.isdigit() for c in s):
        return int(s)
    total, section, last = 0, 0, 0
    for ch in s:
        if ch in CN:
            last = CN[ch]
            section = last
        elif ch in UNIT:
            u = UNIT[ch]
            if u >= 100:
                section = (section or 1) * u
                total += section
                section = 0
            else:                       # 十/拾/廿/卅
                section = (section or 1) * u
                total += section
                section = 0
        else:
            return None
    return total + section


RE_VOL = re.compile(r"^第([%s]+)[卷巻冊册回巷州珊蕾拳壶春琴奏界长世中套巨叁弍]$"
                     % "〇零一二三四五六七八九十百千万萬廿卅兩两壹贰叁肆伍陆柒捌玖拾佰仟")


def vol_num(t):
    m = RE_VOL.match(t.strip())
    if not m:
        return None
    return cn2num(m.group(1))


def main():
    d = json.load(open(os.path.join(BASE, "work", "lhm_teng_base3.json"), encoding="utf-8"))
    pages = d["pages"]
    rows = load_rows(pages)
    verses = load_v98_verses(verbose=False)
    vtexts = [v[1] for v in verses]

    z = np.load(os.path.join(OUTDIR, "line_map8.npz"))
    row2v, vconf = z["row2v"], z["vconf"]

    # ---- 1998 侧卷标 → 卷号 ----
    v98 = {}
    for i, t in enumerate(vtexts):
        n = vol_num(t)
        if n is not None and n > 0:
            v98.setdefault(n, []).append(i)
    print("1998 卷标：%d 个卷号，%d 条" % (len(v98), sum(len(v) for v in v98.values())))
    ns = sorted(v98)
    print("  卷号范围 %d ~ %d，样本: %s" % (ns[0], ns[-1],
          {k: v98[k][:3] for k in ns[:5]}))

    # ---- 誊印侧册首卷号 → (行号, 册) ----
    byf = collections.OrderedDict()
    for i, (h, pi, li) in enumerate(rows):
        byf.setdefault(pages[pi]["f"], []).append(i)
    tg = []
    for f, ris in byf.items():
        for i in ris[:3]:
            n = vol_num(rows[i][0])
            if n is not None and n > 0:
                tg.append((i, n, f))
    print("誊印册首卷号行: %d 条" % len(tg))

    # ---- 配对：誊印卷号 n ↔ 1998 卷号 n-1 ----
    pairs = []
    for i, n, f in tg:
        cands = v98.get(n - 1, [])
        if not cands:
            continue
        # 同卷号出现多次时取最近的（按行序单调）
        pairs.append((i, n, cands, f))
    print("可配对: %d 条" % len(pairs))

    # 1998 同卷号多次出现的，按卷号递增顺序取首个
    used = set()
    print("\n%-8s %-6s %-10s %-10s %-8s %s"
          % ("誊印行", "誊卷", "1998卷", "1998韵句", "DP对齐", "差值"))
    diffs = []
    prev_v = -1
    for i, n, cands, f in pairs:
        cand = [c for c in cands if c > prev_v]
        if not cand:
            continue
        v = cand[0]
        prev_v = v
        dpv = int(row2v[i])
        dv = (dpv - v) if dpv >= 0 else None
        if dv is not None:
            diffs.append(dv)
        print("%-8d %-6d %-10d %-10d %-8s %s"
              % (i, n, n - 1, v, dpv if dpv >= 0 else "未对齐",
                 dv if dv is not None else "-"))
    if diffs:
        diffs = np.array(diffs)
        print("\nDP 与卷号锚点的偏差: 中位 %.0f  均值 %.0f  std %.0f  min %d  max %d"
              % (np.median(diffs), diffs.mean(), diffs.std(), diffs.min(), diffs.max()))
        print("  |偏差|<500 占 %.1f%%  <2000 占 %.1f%%  <5000 占 %.1f%%"
              % (100 * (np.abs(diffs) < 500).mean(),
                 100 * (np.abs(diffs) < 2000).mean(),
                 100 * (np.abs(diffs) < 5000).mean()))


if __name__ == "__main__":
    main()
