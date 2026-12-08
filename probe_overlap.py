"""语料复用度探测：把《繡像筆生花》与文件夹里所有校对本做长 n-gram 匹配，
量化「有多少比例的文本能在校对本中找到对应，从而直接借用其标点与用字」。

方法：
  1. 各语料转简体空间、只留汉字
  2. 统计语料 A 的 12-gram 集合
  3. 逐段扫描语料 B，命中比例
"""
import os, re, sys, glob
from collections import defaultdict

BASE = r"D:\文稿夹\新书"
N = 12


def han_only(t):
    return "".join(re.findall(r"[一-鿿]", t))


def main():
    from opencc import OpenCC
    cc = OpenCC("t2s")

    def load(p):
        t = open(p, encoding="utf-8", errors="ignore").read()
        return han_only(cc.convert(t))

    target = load(os.path.join(BASE, "繡像筆生花-全文整理.txt"))
    print("目标(笔生花) 汉字", len(target))

    cands = []
    cands += glob.glob(os.path.join(BASE, "*.txt"))
    for d in ("书", "元", "宋", "明", "清", "荣耀笔记-20261002-230532-txt-多文件"):
        cands += glob.glob(os.path.join(BASE, d, "*.txt"))
    for sub in ("红楼梦影/01_维基文库版", "红楼梦影/02_读点古籍版"):
        cands += glob.glob(os.path.join(BASE, sub, "*.txt"))

    tset = set(target[i:i + N] for i in range(0, len(target) - N, 3))
    print("目标 n-gram 集合", len(tset))

    results = []
    for p in cands:
        try:
            if os.path.getsize(p) < 20000:
                continue
            if "筆生花" in os.path.basename(p):
                continue
            s = load(p)
            if len(s) < N * 10:
                continue
            sset = set(s[i:i + N] for i in range(0, len(s) - N, 3))
            inter = len(tset & sset)
            cov = inter / max(len(tset), 1)
            cov2 = inter / max(len(sset), 1)
            results.append((cov, cov2, len(s), os.path.basename(p)))
            del s, sset
        except Exception as e:
            pass
    results.sort(reverse=True)
    print(f"\n{'覆盖率(目标被覆盖)':>18} {'对方被覆盖':>12} {'字数':>10}  文件")
    for cov, cov2, n, name in results[:30]:
        print(f"{cov*100:17.2f}% {cov2*100:11.2f}% {n:10d}  {name}")


if __name__ == "__main__":
    main()
