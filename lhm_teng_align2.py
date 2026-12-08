# -*- coding: utf-8 -*-
"""《榴花梦》誊印本：韵句边界求解（用 1998 版金标准反推切分规律）。

问题
----
誊印本 OCR 的「行」是**原书竖列**，一列 5~7 字（韵文区），
且列边界与韵句边界**不对齐**（例：p19 的列拼起来按 7 字切，
从第 12 句起才与真实韵脚吻合 —— 说明前面偏移了几字）。

而誊印本**没有任何标点**，所以要自己定韵句边界。

办法：用 1998 版（人类精校、有标点）作参照
----------------------------------------
1. 先把誊印本的连续流与 1998 版对应段**对齐**（字符级）；
2. 从 1998 版取该段的**句界位置**（人工标点）；
3. 由此得到誊印本流上的韵句边界；
4. 反推「列边界 vs 韵句边界」的偏移规律，用于**没有参照的段落**。

这一轮先做第 1~3 步：对齐一小段，验证可行性。
"""
import os
import re
import sys
import json
import glob
import argparse
import difflib
import collections

import opencc

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
VOLS = os.path.join(BASE, "work", "lhm_v98_vols")
HAN = re.compile(r"[一-鿿]")
_t2s = opencc.OpenCC("t2s")


def simp(s):
    return _t2s.convert("".join(HAN.findall(s)))


def load_base():
    d = json.load(open(os.path.join(BASE, "work", "lhm_teng_base.json"),
                       encoding="utf-8"))
    return d["pages"]


def streams_by_file(pages):
    """-> {文件名: [(页号, 该页列列表)]}"""
    out = collections.OrderedDict()
    for pg in pages:
        out.setdefault(pg["f"], []).append(
            (pg["p"], [t for t, k in zip(pg["u"], pg["k"]) if k == "t"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", type=int, default=120)
    ap.add_argument("--nvol", type=int, default=0, help="只查前 N 卷")
    args = ap.parse_args()

    pages = load_base()
    sf = streams_by_file(pages)
    files = list(sf.keys())

    # 誊印本全文（简体），按文件顺序
    full_parts = []
    for f in files:
        for pno, cols in sf[f]:
            full_parts.append("".join(cols))
    full = "".join(full_parts)
    print("誊印本全文 %d 字（%d 册）" % (len(full), len(files)))

    # 1998 版全文（简体），带标点
    vols = sorted(int(re.search(r"v(\d+)\.txt$", p).group(1))
                  for p in glob.glob(os.path.join(VOLS, "v*.txt")))
    if args.nvol:
        vols = vols[:args.nvol]
    vtext = ""
    for v in vols:
        t = simp(open(os.path.join(VOLS, "v%03d.txt" % v), encoding="utf-8",
                      errors="replace").read())
        vtext += t + "\n"
    print("1998 版 %d 卷 %d 字" % (len(vols), len(vtext)))

    # 探针匹配：取誊印本流里的一段，在 1998 版里找
    ok = 0
    tried = 0
    results = []
    step = 4000
    for off in range(0, min(len(full), 120000), step):
        probe = full[off:off + args.probe]
        if len(probe) < args.probe:
            break
        tried += 1
        j = vtext.find(probe)
        if j < 0:
            # 退化：取前 30 字
            j = vtext.find(probe[:30])
        if j >= 0:
            ok += 1
            results.append((off, j, probe[:20]))
    print("\n长探针(%d字)直接命中 %d/%d" % (args.probe, ok, tried))

    # 用 difflib 做局部对齐：取誊印本一段，与 1998 版最佳窗口比对
    sm = difflib.SequenceMatcher(None, full[5000:5000 + 300], vtext[:200000],
                                  autojunk=False)
    blocks = sm.get_matching_blocks()
    if blocks:
        b = max(blocks, key=lambda x: x.size)
        print("局部对齐最佳块: 誊印本@%d <-> 1998版@%d 长 %d"
              % (b.a, b.b, b.size))
        print("  誊印本: %s" % full[b.a:b.a + min(60, b.size)])
        print("  1998  : %s" % vtext[b.b:b.b + min(60, b.size)])


if __name__ == "__main__":
    main()
