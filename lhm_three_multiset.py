# -*- coding: utf-8 -*-
"""《榴花梦》誊印全本 ↔ 1998 版 / 晋江版：全书级多重集对照。

为什么不用 8-gram 命中率
-----------------------
此前测得「晋江↔誊印 1.4% / 1998↔誊印 1.3%」，据此判「不同底本」。
但该指标依赖「连续多字完全正确」，而散布型 OCR 错误下这个前提不成立
（连续 4 字正确率仅 16.81%）。本轮改用对散布错误稳健的指标：

  * 字符集 Jaccard
  * 多重集覆盖率（双向）
  * 贪心子序列匹配率（保序，抗漏字）

另注：誊印本 186 个 txt 中没有「第N卷」标记（实测 0 处），
故只能做**全书级**对照；要切卷需另找锚点。
"""
import os, re, glob, collections, sys

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"
TY = os.path.join(NEWBOOK, "榴花梦-李桂玉", "誊印全本")
V98DIR = os.path.join(BASE, "work", "lhm_v98_vols")
JJ = os.path.join(NEWBOOK, "榴花梦晋江版")

HAN = re.compile(r"[一-鿿]")


def han(s):
    return "".join(HAN.findall(s))


def read(p):
    return open(p, encoding="utf-8", errors="replace").read()


def load_ty():
    fs = sorted(glob.glob(os.path.join(TY, "*.txt")))
    parts = []
    for f in fs:
        name = os.path.basename(f)
        parts.append((name, han(read(f))))
    return parts


def load_v98():
    fs = sorted(glob.glob(os.path.join(V98DIR, "v*.txt")))
    return [(os.path.basename(f), han(read(f))) for f in fs]


def load_jj():
    fs = sorted(glob.glob(os.path.join(JJ, "*.txt")))
    out = []
    for f in fs:
        if "卷" not in os.path.basename(f):
            continue
        out.append((os.path.basename(f), han(read(f))))
    return out


def jacc(a, b):
    A, B = set(a), set(b)
    return len(A & B) / max(1, len(A | B))


def cover(src, dst):
    cs, cd = collections.Counter(src), collections.Counter(dst)
    inter = sum(min(v, cd.get(k, 0)) for k, v in cs.items())
    return inter / max(1, len(src))


def greedy(needle, hay):
    pos = {}
    for i, c in enumerate(hay):
        pos.setdefault(c, []).append(i)
    idx = matched = 0
    for c in needle:
        lst = pos.get(c)
        if not lst:
            continue
        lo, hi = 0, len(lst)
        while lo < hi:
            mid = (lo + hi) // 2
            if lst[mid] < idx:
                lo = mid + 1
            else:
                hi = mid
        if lo < len(lst):
            idx = lst[lo] + 1
            matched += 1
    return matched / max(1, len(needle))


def main():
    print("载入中 ...")
    ty = load_ty()
    v98 = load_v98()
    jj = load_jj()
    ty_all = "".join(t for _, t in ty)
    v98_all = "".join(t for _, t in v98)
    jj_all = "".join(t for _, t in jj)
    print("誊印本 %d 文件 %d 字" % (len(ty), len(ty_all)))
    print("1998 版 %d 卷 %d 字" % (len(v98), len(v98_all)))
    print("晋江版 %d 卷 %d 字" % (len(jj), len(jj_all)))

    print("\n%-18s %8s %8s %8s %8s" % ("对照", "Jaccard", "覆A→B", "覆B→A", "贪心匹配"))
    for tag, a, b in (("誊印↔1998", ty_all, v98_all),
                      ("誊印↔晋江", ty_all, jj_all),
                      ("1998↔晋江", v98_all, jj_all)):
        j = jacc(a, b)
        c1 = cover(a, b)
        c2 = cover(b, a)
        # 贪心：取 A 的 4 段 50 字探针
        rates = []
        for f in (0.1, 0.35, 0.6, 0.85):
            i = int(len(a) * f)
            rates.append(greedy(a[i:i + 50], b))
        print("%-18s %8.4f %8.4f %8.4f %8.4f"
              % (tag, j, c1, c2, sum(rates) / len(rates)))

    # 誊印本 ↔ 1998 各卷：找最接近的卷（看是否有卷级对应）
    print("\n誊印本各册 ↔ 1998 版各卷（每册取前 2000 字做贪心匹配，取最佳）")
    v98_sets = {name: set(t) for name, t in v98}
    v98_text = {name: t for name, t in v98}
    hits = []
    for name, t in ty[:20]:           # 先看前 20 册
        if len(t) < 500:
            continue
        probe = t[:1500]
        best = (0.0, None)
        for vn, vt in v98_text.items():
            r = greedy(probe[:400], vt)
            if r > best[0]:
                best = (r, vn)
        hits.append((name[:46], best[1], best[0]))
    for nm, vn, r in hits:
        print("   %-46s -> %-10s 匹配率 %.3f" % (nm, vn, r))


if __name__ == "__main__":
    main()
