# -*- coding: utf-8 -*-
"""跨版本卷对齐：《榴花梦》1998 版 360 卷 ↔ 晋江版 125 卷。

问题
----
上一轮只在 1998 版留出卷 341~360、在晋江版留出卷 106~126，
但两版是**同一故事的不同版本**（内容高度重复）。
实测：evalA2_jjhold（晋江卷106~126）与 v98 训练源重叠 **45.5%** ——
说明晋江版这几卷的内容，在 1998 版的**其他卷号**里也出现过。

所以留出协议必须是**成对**的：留出某段故事，两版都要留。

本脚本
------
1. 用 30 字探针把晋江版每卷的内容在 1998 版各卷里定位，
   建立「晋江卷 -> 1998 卷集合」的映射；
2. 反向亦然；
3. 输出「故事进度对齐表」：两个版本各卷对应的故事段落。

依据是**内容**而非卷号 —— 卷号两版根本不对应
（1998 版 360 卷 vs 晋江版 125 卷，比例约 2.88:1）。
"""
import os
import re
import sys
import json
import glob
import argparse
import collections

import numpy as np
import opencc

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"
HAN = re.compile(r"[一-鿿]")
_t2s = opencc.OpenCC("t2s")


def han(s):
    return "".join(HAN.findall(s))


def cn2int(s):
    D = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
         "六": 6, "七": 7, "八": 8, "九": 9}
    if "百" in s:
        a, b = s.split("百")
        return (D.get(a, 1) if a else 1) * 100 + (cn2int(b) if b else 0)
    if "十" in s:
        a, b = s.split("十")
        return (D.get(a, 1) if a else 1) * 10 + (D.get(b, 0) if b else 0)
    v = 0
    for c in s:
        v = v * 10 + D.get(c, 0)
    return v


def load_v98():
    out = {}
    for p in sorted(glob.glob(os.path.join(BASE, "work", "lhm_v98_vols", "v*.txt"))):
        v = int(re.search(r"v(\d+)\.txt$", p).group(1))
        s = open(p, encoding="utf-8", errors="ignore").read()
        out[v] = han(_t2s.convert(s))
    return out


def load_jj():
    out = {}
    for p in sorted(glob.glob(os.path.join(NEWBOOK, "榴花梦晋江版", "*.txt"))):
        m = re.match(r"^\d+_第([一二三四五六七八九十百零]+)卷\.txt$",
                     os.path.basename(p))
        if not m:
            continue
        s = open(p, encoding="utf-8", errors="ignore").read()
        out[cn2int(m.group(1))] = han(_t2s.convert(s))
    return out


def probes(text, win=24, step=400):
    out = []
    for k in range(0, max(1, len(text) - win), step):
        p = text[k:k + win]
        if len(p) >= win:
            out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(BASE, "work",
                                                  "lhm_vol_align.json"))
    args = ap.parse_args()

    v98 = load_v98()
    jj = load_jj()
    print("1998 版 %d 卷，晋江版 %d 卷" % (len(v98), len(jj)))

    # ---- 晋江卷 -> 1998 卷 ----
    print("\n== 晋江卷 -> 1998 卷 ==")
    jj2v98 = {}
    for jv, txt in sorted(jj.items()):
        ps = probes(txt)
        if not ps:
            continue
        hit = collections.Counter()
        for v, vtxt in v98.items():
            c = sum(1 for p in ps if p in vtxt)
            if c:
                hit[v] = c
        if hit:
            best = hit.most_common(3)
            jj2v98[jv] = [(v, c, len(ps)) for v, c in best]
        else:
            jj2v98[jv] = []
    for jv in sorted(jj2v98):
        b = jj2v98[jv]
        if b:
            print("  晋江卷%-4d -> 1998 卷 %s" % (
                jv, ", ".join("v%d(%.0f%%)" % (v, 100.0 * c / n)
                              for v, c, n in b)))

    # ---- 1998 卷 -> 晋江卷 ----
    print("\n== 1998 卷 -> 晋江卷 ==")
    v982jj = {}
    for vv, txt in sorted(v98.items()):
        ps = probes(txt)
        if not ps:
            continue
        hit = collections.Counter()
        for jv, jtxt in jj.items():
            c = sum(1 for p in ps if p in jtxt)
            if c:
                hit[jv] = c
        if hit:
            best = hit.most_common(3)
            npr = len(ps)
            v982jj[vv] = [(jv, c, npr) for jv, c in best]
        else:
            v982jj[vv] = []

    # 压缩显示：只打印 v98 卷 330~360 与对应晋江卷
    print("  （仅显示 v98 卷 320~360）")
    for vv in sorted(v982jj):
        if vv < 320:
            continue
        b = v982jj[vv]
        if b:
            print("  v98卷%-4d -> 晋江卷 %s" % (
                vv, ", ".join("jj%d(%.0f%%)" % (j, 100.0 * c / n)
                              for j, c, n in b)))
        else:
            print("  v98卷%-4d -> (未命中)" % vv)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"jj2v98": {str(k): v for k, v in jj2v98.items()},
                   "v982jj": {str(k): v for k, v in v982jj.items()}},
                  f, ensure_ascii=False, indent=1)
    print("\n-> %s" % args.out)


if __name__ == "__main__":
    main()
