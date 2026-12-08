# -*- coding: utf-8 -*-
"""用列索引缓存做全库联句检索（秒级）。

用法：
  python search_couplet.py 23 "參聖母重邀雨澤勒生八共返雲乾"
  python search_couplet.py --all      # 打印《全文整理》全部回的首联
"""
import os, sys, json, difflib

BASE = os.path.dirname(os.path.abspath(__file__))
IDX = os.path.join(BASE, "work", "col_index.json")
TXT = r"D:\文稿夹\新书\繡像筆生花-邱心如\繡像筆生花-全文整理.txt"

try:
    import zhconv
    def s2t(s):
        return zhconv.to_traditional(s)
except Exception:
    def s2t(s):
        return s

_IDX = None


def index():
    global _IDX
    if _IDX is None:
        _IDX = json.load(open(IDX, encoding="utf-8"))
    return _IDX


def sim(a, b):
    return difflib.SequenceMatcher(None, s2t(a), s2t(b)).ratio()


def search(target, topn=6, minsim=0.0):
    rows = index()["all"]
    tgt = s2t(target)
    scored = []
    for p, t, x0, x1 in rows:
        # 栏文本按竖排自右向左连续，取任意长度子串比较代价高；
        # 这里用「栏首 len(tgt) 字」与「栏尾 len(tgt) 字」两窗口 + 整栏
        n = len(tgt)
        best = 0.0
        for seg in (t[:n], t[-n:] if len(t) > n else t):
            s = sim(tgt, seg)
            if s > best:
                best = s
        if best >= minsim:
            scored.append((best, p, t, x0))
    scored.sort(key=lambda r: -r[0])
    return scored[:topn]


def titles():
    """解析《全文整理》-> {回号: (首联, 次联)}"""
    lines = [l.strip() for l in open(TXT, encoding="utf-8").read().split("\n")]
    out = {}
    for i, l in enumerate(lines):
        if l.startswith("—") and i + 1 < len(lines):
            nxt = lines[i + 1]
            if nxt.startswith("第") and "回" in nxt:
                body = nxt[len(nxt):]
                out[i] = nxt
    # 目录区（第 38-79 行）条目
    tab = {}
    for l in lines[30:90]:
        if l.startswith("第") and "回" in l:
            head = l.split("回")[0] + "回"
            rest = l.split("回", 1)[1].strip()
            try:
                v = int_to_cn(head)
            except Exception:
                continue
            if v:
                tab[v] = (head, rest)
    return out, tab


CN = "零一二三四五六七八九"


def int_to_cn(s):
    s = s.replace("第", "").replace("回", "")
    if s.isdigit():
        n = int(s)
    else:
        total = 0
        if "十" in s:
            a, _, b = s.partition("十")
            total = (CN.index(a) + 1 if a else 1) * 10
            if b:
                total += CN.index(b)
        else:
            total = CN.index(s)
    return total


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--all":
        _, tab = titles()
        for v in sorted(tab):
            head, rest = tab[v]
            print("%-4d %s  %s" % (v, head, rest))
    else:
        v = int(sys.argv[1])
        tgt = sys.argv[2]
        print("=== 回%d 目标 %r" % (v, tgt))
        for s, p, t, x0 in search(tgt):
            print("   sim=%.3f  p%-5d x0=%-6.0f %r" % (s, p, x0, t[:46]))
