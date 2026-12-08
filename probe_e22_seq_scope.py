# -*- coding: utf-8 -*-
"""**探针：v<0 的行到底是什么？（E-4i 续②）**

`probe_e21` 已查明：**全部 32,739 条 v<0 的行都是「序」**
（样例：page=1 起连续 20 字长行，内容是「榴花萝亭…文人立著书成有以寓意寄情…」）。

1998 影印排印本**没有《序》**（已知事实，见 MEMORY 教训 3），
而誊印本卷一前 ~50 页是序 ⇒ **物理上不可能对齐**。

本脚本量化：
① 序的**确切范围**（页码区间、册号、行数、字数）；
② 序之后是否还有「非序的 v<0 行」（= 真正的算法损失）；
③ 把序单独剔除后，**真正的对齐成功率**是多少；
④ 序的内容是否已在交付物里（避免重复劳动 / 确认影响面）。
"""
import os
import re
import sys
import json
import time
import argparse
import collections

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
ALIGN_DIR = os.path.join(BASE, "work", "lhm_align_page")
BASE3 = os.path.join(BASE, "work", "lhm_teng_base3.json")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()

    d = json.load(open(BASE3, encoding="utf-8"))
    pages = d["pages"]
    z = np.load(os.path.join(ALIGN_DIR, "line_map12mr.npz"), allow_pickle=True)
    r2v = z["row2v"]
    rm = z["rowmeta"]

    # 每页对应哪个文件（册）
    pg_file = [pg.get("f", "") for pg in pages]

    # 逐页统计 v<0
    vneg_by_page = collections.Counter()
    vneg_rows = []
    for ri in range(len(r2v)):
        if int(r2v[ri]) < 0:
            pi, li = int(rm[ri][0]), int(rm[ri][1])
            vneg_by_page[pi] += 1
            vneg_rows.append((pi, li))

    print("  v<0 行总数：%d，涉及页 %d" % (len(vneg_rows), len(vneg_by_page)))

    # 序的页区间：找「连续的前缀」
    pgs_sorted = sorted(vneg_by_page)
    first, last = pgs_sorted[0], pgs_sorted[-1]
    # 连续性检查：从 first 开始，每页都有 v<0 才算序区
    seq_pages = []
    p = first
    while p in vneg_by_page:
        seq_pages.append(p)
        p += 1
    print("  序的页区间：page %d ~ %d（连续 %d 页）"
          % (first, last, len(seq_pages)))
    print("  首个非序的 v<0 页：%s" % (last + 1 if last + 1 in vneg_by_page
                                       else "无（连续到末尾）"))
    # 落在序区之外的 v<0 页
    outside = [p for p in pgs_sorted if p not in set(seq_pages)]
    print("  ★ 序区**之外**的 v<0 页：%s"
          % (outside[:20] + (["..."] if len(outside) > 20 else []) if outside
             else "无 ⇒ 全部 v<0 都是序"))

    # 序区涉及的册
    vols = collections.OrderedDict()
    for p in seq_pages:
        f = pg_file[p]
        vols.setdefault(f, 0)
        vols[f] += vneg_by_page[p]
    print()
    print("  序区涉及的册文件（前 10）：")
    for f, n in list(vols.items())[:10]:
        print("    %-46s v<0 行 %d" % (f.replace("_RapidOCRver_", ""), n))
    print("    共 %d 个册文件" % len(vols))

    # 序的字数
    n_chars = 0
    for pi, li in vneg_rows:
        pg = pages[pi]
        t = pg["u"][li]
        n_chars += len(HAN.findall(t))
    print("  序的总字数：%d" % n_chars)

    # 剔除序后的真实对齐率
    n_seq_rows = len(seq_pages)
    n_total = len(r2v)
    n_align = int((r2v >= 0).sum())
    # 序区里也可能被对齐上的行（错配！），要查
    seq_row_set = set()
    for ri in range(n_total):
        pi, li = int(rm[ri][0]), int(rm[ri][1])
        if pi in set(seq_pages):
            seq_row_set.add(ri)
    n_seq_aligned = sum(1 for ri in seq_row_set if int(r2v[ri]) >= 0)
    print()
    print("  序区内的行：%d，其中**被对齐上**的：%d（%s）"
          % (len(seq_row_set), n_seq_aligned,
             "★ 错配！" if n_seq_aligned else "无错配 ✓"))
    rest = n_total - len(seq_row_set)
    rest_align = n_align - n_seq_aligned
    print("  ★ 剔除序后：对齐 %d / %d = %.2f%%"
          % (rest_align, rest, 100.0 * rest_align / max(1, rest)))

    # 序是否已在交付物里
    out_path = r"D:\文稿夹\新书\榴花梦-李桂玉\榴花梦-機械校對版.txt"
    if os.path.exists(out_path):
        txt = open(out_path, encoding="utf-8").read()
        head = txt[:4000]
        hit = "榴花萝亭" in txt
        print("  交付的機械校對版里是否含序的首句「榴花萝亭」：%s" % ("是 ✓" if hit else "否"))

    res = {"n_vneg_rows": len(vneg_rows),
           "seq_page_range": [first, last],
           "n_seq_pages": len(seq_pages),
           "n_vneg_pages_outside_seq": len(outside),
           "outside_pages": outside[:50],
           "n_vols_in_seq": len(vols),
           "seq_chars": n_chars,
           "n_seq_rows": len(seq_row_set),
           "n_seq_aligned": n_seq_aligned,
           "rest_align_pct": round(100.0 * rest_align / max(1, rest), 3),
           "overall_align_pct": round(100.0 * n_align / n_total, 3)}
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print("\n-> %s" % a.out)
    print("耗时 %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
