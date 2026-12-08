# -*- coding: utf-8 -*-
"""《再生缘》OCR 行序还原：穷举 4 种读法变换，看哪种能连续匹配精校本。

背景
----
CADAL / NLC 的 OCR txt 里，一行 2~10 字，是竖排古本被切成的**栏**。
问题：这些栏在 txt 里的**排列顺序**与真实阅读顺序（右起竖排）的关系。

判据
----
用简体精校本（转繁体后）作探针，在变换后的 OCR 流里找
「最长连续匹配」。匹配长度从 2-3 字跳到 30+ 字，即为正解。
"""
import os, re, glob, sys, difflib, collections

BASE = r"D:\文稿夹\新书"
CHEN = os.path.join(BASE, "再生缘-陈端生.txt")
NLC = os.path.join(BASE, "再生緣_NLC892_抄本")
CAD = os.path.join(BASE, "再生緣全傳_CADAL_IA")
HAN = re.compile(r"[一-鿿]")
PAGE_SEP = re.compile(r"^=+\s*第\s*(\d+)\s*页\s*=+$")


def load(p):
    return open(p, encoding="utf-8", errors="replace").read()


def han(s):
    return "".join(HAN.findall(s))


def to_trad(s):
    try:
        import opencc
        cc = opencc.OpenCC("s2t")
        return cc.convert(s)
    except Exception:
        import zhconv
        return zhconv.convert(s, "zh-hant")


def pages_of(path):
    out, cur = [], None
    for l in load(path).split("\n"):
        s = l.strip()
        m = PAGE_SEP.match(s)
        if m:
            cur = (int(m.group(1)), [])
            out.append(cur)
            continue
        if cur is None:
            cur = (0, [])
            out.append(cur)
        if s and s != "无识别文字":
            cur[1].append(s)
    return out


def variants(pgs):
    """4 种读法变换 -> 文本流"""
    def cat(seq):
        return "".join("".join(x) for x in seq)
    yield "A 原序", cat([l for _, l in pgs])
    yield "B 页内逆序", cat([list(reversed(l)) for _, l in pgs])
    yield "C 行内逆序", cat([list(reversed(x)) for _, l in pgs for x in l])
    yield "D 页内+行内双逆", cat([list(reversed(list(reversed(x)))) for _, l in pgs for x in l])


def longest(needle, hay):
    sm = difflib.SequenceMatcher(None, needle, hay, autojunk=False)
    return sm.find_longest_match(0, len(needle), 0, len(hay)).size


def main():
    s = load(CHEN)
    lines = [l.strip() for l in s.split("\n")]
    start = 0
    for i, l in enumerate(lines):
        if l.startswith("序言"):
            start = i + 1
            break
    chen = han("".join(l for l in lines[start:] if l))
    trad = to_trad(chen)
    probes = [trad[int(len(trad) * f):int(len(trad) * f) + 30]
              for f in (0.05, 0.3, 0.55, 0.8)]

    for tag, d, fname in (
            ("CADAL 一", CAD, "CADAL02110923 再生緣全傳（一）.txt"),
            ("NLC 第1冊", NLC, "NLC892-411999028375-148319 再生緣 第1冊.txt")):
        p = os.path.join(d, fname)
        if not os.path.exists(p):
            continue
        pgs = pages_of(p)
        print("\n=== %s === 页数 %d" % (tag, len(pgs)))
        # 变体 C/D 需要把页结构打平，单独构造
        for name, flow in variants(pgs):
            scores = [longest(pr, flow) for pr in probes]
            print("   %-16s 最长连续匹配: %s   均值 %.1f"
                  % (name, scores, sum(scores) / len(scores)))

        # 关键：单页内试验 —— 页内行序 + 行内字序 的 4 种组合
        print("   -- 单页内 4 种组合（用第 10 页）--")
        pno, ls = pgs[9]
        combos = {
            "行序正+字序正": "".join(ls),
            "行序逆+字序正": "".join(reversed(ls)),
            "行序正+字序逆": "".join("".join(reversed(x)) for x in ls),
            "行序逆+字序逆": "".join("".join(reversed(x)) for x in reversed(ls)),
        }
        for name, flow in combos.items():
            print("      %-14s %r" % (name, flow[:70]))


if __name__ == "__main__":
    main()
