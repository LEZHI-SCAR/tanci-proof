# -*- coding: utf-8 -*-
"""E-53e 定位 E-53 全书级验证里那「1 列不一致」（反推法自洽性检验）。"""
import os
import sys

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

NEW = os.path.join(BASE, "work", "teng3_v4_model2_audit.tsv")
FIX = os.path.join(BASE, "work", "_ab_fixed.tsv")


def derive_fixed(puncts, roles):
    ps = puncts.split("|")
    rs = roles.split("|")
    return "|".join("，" if r == "grid_model" else x for r, x in zip(rs, ps))


def load(p):
    d = {}
    with open(p, encoding="utf-8", errors="replace") as f:
        f.readline()
        for ln in f:
            q = ln.rstrip("\n").split("\t")
            if len(q) < 9:
                continue
            d[(q[0], q[1], q[2], q[3])] = (q[5], q[6], q[7], q[8])
    return d


new = load(NEW)
fix = load(FIX)
print("新版 %d 列 / fixed 跑批 %d 列" % (len(new), len(fix)))

n_bad = 0
for k, (nseg, pts, roles, txt) in new.items():
    if k not in fix:
        continue
    d = derive_fixed(pts, roles)
    if d != fix[k][1]:
        n_bad += 1
        print()
        print("★ 不一致列：%s" % (k,))
        print("   新版 roles : %s" % roles)
        print("   新版 puncts: %s" % pts)
        print("   反推 fixed : %s" % d)
        print("   真实 fixed : %s" % fix[k][1])
        print("   真实 roles : %s" % fix[k][2])
        print("   文字       : %s" % txt)
        print("   段数 新=%s / 真实=%s" % (nseg, fix[k][0]))
        for i, (a, b, r) in enumerate(zip(fix[k][1].split("|"), d.split("|"), fix[k][2].split("|"))):
            if a != b:
                print("   ⇒ 段 %d（role=%s）：真实「%s」 vs 反推「%s」" % (i, r, a, b))
print()
print("不一致列数：%d" % n_bad)
