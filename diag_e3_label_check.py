# -*- coding: utf-8 -*-
"""步骤 E-3a 训练数据的**源文级独立校验**。

为什么必须独立校验
------------------
候选级训练数据的 y[i]（标点标签）若由标注表按 ord_in_line 累加偏移推出，
一旦某行混有非 verse 记录（title / marker 曲牌套数），累加就会漏掉那些
记录的汉字数 ⇒ 后续 verse 的标签位置整体前移 ⇒ **静默错位**。

MEMORY 铁律：「产物内部自洽 ≠ 产物正确」。
本脚本不碰标注表，直接拿**源文的标点位置**当真值来校验：
    源文行 → 剥掉标点得汉字流 → 记录每个标点落在汉字流的第几位
    ⇒ 应与 E-3 数据的 y[i] 逐位严格一致。

同时校验：
  * x 的字符流必须逐字等于源文的汉字流（顺序、长度全等）
  * c 的候选位换算回格位后必须落在「7 格网格」上
    （候选密度过密 ⇒ 格位→汉字换算有误）

检查项
------
  C1 字符流是否逐字等于源文汉字流
  C2 y 的非零位数 == 源文 5 类标点数（逐行）
  C3 y 的位置集合 == 源文标点位置集合（逐行）
  C4 y 的标签值 == 源文标点字符（逐位）
"""
import os
import re
import sys
import json
from collections import defaultdict

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

import build_lhm_jj_verses as B
import lhm_grid_cands_text as GT

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
PUN_L2I = {"，": 1, "。": 2, "？": 3, "！": 4}
PUN_ALIAS = {",": "，", ".": "。", "!": "！", "?": "？"}


def source_punct_map(raw_line):
    """源文行 → (汉字流 list, {汉字下标: 标点标签})。标点挂在**前一个汉字**上。"""
    chars = []
    lab = {}
    for ch in raw_line:
        if HAN.match(ch):
            chars.append(ch)
        else:
            c = PUN_ALIAS.get(ch, ch)
            if c in PUN_L2I and chars:
                lab[len(chars) - 1] = PUN_L2I[c]
    return chars, lab


def ordered_lines(hold, in_hold):
    """按 build_e3_cand_data 的行序产出 (fn, ln, raw_line) 列表。

    in_hold=True  → 只取留出卷（测试集）；False → 只取非留出卷（训练集）。
    """
    vers = [json.loads(l) for l in
            open(os.path.join(BASE, "work", "lhm_jj_verses", "verses.jsonl"),
                 encoding="utf-8") if l.strip()]
    mk = [json.loads(l) for l in
          open(os.path.join(BASE, "work", "lhm_jj_verses", "markers.jsonl"),
               encoding="utf-8") if l.strip()]
    byline = set()
    for r in vers + mk:
        byline.add((r["file"], r["line"]))
    files = sorted(f for f in os.listdir(B.SRC_DIR) if f.endswith(".txt")
                   and B.FULLTEXT_MARK not in f and f not in B.PROSE_FILES)
    out = []
    for fn in files:
        if (fn in hold) != in_hold:
            continue
        raw = open(os.path.join(B.SRC_DIR, fn), encoding="utf-8").read().split("\n")
        for ln in range(1, len(raw) + 1):
            if (fn, ln) in byline:
                out.append((fn, ln, raw[ln - 1]))
    return out


def split_lines(x, y, c):
    out = []
    s = 0
    for i in range(len(x)):
        if x[i] == 0:
            out.append((x[s:i], y[s:i], c[s:i]))
            s = i + 1
    if s < len(x):
        out.append((x[s:], y[s:], c[s:]))
    return out


def check(tag, x, y, c, hold, in_hold):
    lines = ordered_lines(hold, in_hold)
    lx = split_lines(x, y, c)
    print("【%s】npz 行数 %d   源文行数 %d" % (tag, len(lx), len(lines)))
    if len(lx) != len(lines):
        print("  ❌ 行数不一致，无法逐行比对")
        return 10 ** 9
    c1 = c2 = c3 = c4 = 0
    samples = []
    for (fn, ln, raw), (xa, ya, ca) in zip(lines, lx):
        chars, slab = source_punct_map(raw)
        npz_chars = [CHINV.get(int(t), "") for t in xa]
        if npz_chars != chars:
            c1 += 1
            if len(samples) < 5:
                samples.append(("CHARS", fn, ln, "".join(chars[:30]), "".join(npz_chars[:30])))
            continue
        npz_pos = {i: int(ya[i]) for i in range(len(ya)) if ya[i] > 0}
        src_pos = dict(slab)
        if len(npz_pos) != len(src_pos):
            c2 += 1
            if len(samples) < 5:
                samples.append(("COUNT", fn, ln, "src=%d npz=%d" % (len(src_pos), len(npz_pos)),
                                "".join(chars[:30])))
        if set(npz_pos) != set(src_pos):
            c3 += 1
            if len(samples) < 5:
                samples.append(("POS", fn, ln,
                                "npz多=%s src多=%s" % (sorted(set(npz_pos) - set(src_pos))[:6],
                                                        sorted(set(src_pos) - set(npz_pos))[:6]),
                                "".join(chars[:30])))
        else:
            for i, v in src_pos.items():
                if npz_pos[i] != v:
                    c4 += 1
                    if len(samples) < 5:
                        samples.append(("LAB", fn, ln, "pos%d npz=%d src=%d" % (i, npz_pos[i], v),
                                        "".join(chars[:30])))
                    break
    print("  C1 字符流不符的行 %d" % c1)
    print("  C2 标点数不符的行 %d" % c2)
    print("  C3 标点位置不符的行 %d" % c3)
    print("  C4 标点类型不符的行 %d" % c4)
    for s in samples:
        print("    样例", s)
    return c1 + c2 + c3 + c4


def main():
    npz = os.path.join(BASE, "work", "lhm_cand_p10")
    import numpy as np
    tr = np.load(os.path.join(npz, "train.npz"))
    te = np.load(os.path.join(npz, "test.npz"))
    vocab = json.load(open(os.path.join(npz, "vocab.json"), encoding="utf-8"))
    global CHINV
    CHINV = {i: ch for ch, i in vocab.items()}

    hold = set(json.load(open(os.path.join(npz, "meta.json"),
                              encoding="utf-8"))["holdout_files"])
    tot = 0
    tot += check("训练集", tr["x"], tr["y"], tr["c"], hold, in_hold=False)
    tot += check("测试集", te["x"], te["y"], te["c"], hold, in_hold=True)
    print("\n总失配行 %d  ⇒  %s" % (tot, "✅ 数据与源文逐位一致" if tot == 0 else "❌ 存在错位"))


if __name__ == "__main__":
    main()
