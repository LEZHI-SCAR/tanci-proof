# -*- coding: utf-8 -*-
"""《再生缘》精校本 vs OCR 源的**字面**一致性（非连续匹配率）。

为什么要非连续匹配
------------------
OCR 有错字、漏字（散点分布），连续匹配会被单点打断；
《榴花梦》那边已验证：连续 4 字完全正确只有 16.8%。
故用**贪心子序列匹配率**（每个 needle 字符在 hay 中找最早出现），
它对散点错误稳健。

判读
----
  匹配率 ≈ 1.0  ->  同一版本，文字几乎一致
  匹配率 0.6~0.9 ->  同一版本，有异文/错字
  匹配率 < 0.4  ->  不同版本（回次划分或底本不同）
"""
import os, re, glob, sys, collections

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


def to_simp(s):
    import opencc
    cc = opencc.OpenCC("t2s")
    return cc.convert(s)


def to_trad(s):
    import opencc
    cc = opencc.OpenCC("s2t")
    return cc.convert(s)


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


def flows(pgs):
    """(标签, 文本流) 两种读法；统一转简体"""
    fwd = to_simp("".join("".join(l) for _, l in pgs))
    rev = to_simp("".join("".join(reversed(l)) for _, l in pgs))
    return fwd, rev


def greedy_match(needle, hay):
    """贪心子序列：needle 有多少字符能按序在 hay 中找到。"""
    pos = {c: [] for c in set(needle)}
    for i, c in enumerate(hay):
        if c in pos:
            pos[c].append(i)
    idx = 0
    matched = 0
    for c in needle:
        lst = pos.get(c)
        if not lst:
            continue
        # 二分找 >= idx 的位置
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
    s = load(CHEN)
    lines = [l.strip() for l in s.split("\n")]
    start = 0
    for i, l in enumerate(lines):
        if l.startswith("序言"):
            start = i + 1
            break
    chen = han("".join(l for l in lines[start:] if l))
    # **口径统一为简体**：OCR 与精校本都做 t2s。
    # 之前用 s2t 的精校本去比 OCR，导致「一字对应多写法」（為/爲、
    # 嚐/嘗、云/雲）全部失配，匹配率被严重低估。
    chen_simp = to_simp(chen)
    chen_trad = chen_simp          # 变量名沿用，内容已是简体

    print("=" * 76)
    print("《再生缘》精校本 vs OCR 源：字面一致性（贪心子序列匹配率）")
    print("=" * 76)

    for tag, d, fname in (
            ("CADAL 一", CAD, "CADAL02110923 再生緣全傳（一）.txt"),
            ("NLC 第1冊", NLC, "NLC892-411999028375-148319 再生緣 第1冊.txt")):
        p = os.path.join(d, fname)
        if not os.path.exists(p):
            continue
        pgs = pages_of(p)
        fwd, rev = flows(pgs)
        print("\n=== %s === %d 页  %d 字" % (tag, len(pgs), len(fwd)))
        for nm, flow in (("正序", fwd), ("逆序", rev)):
            rates = []
            for f in (0.05, 0.30, 0.55, 0.80):
                i = int(len(chen_trad) * f)
                pr = chen_trad[i:i + 50]
                rates.append(greedy_match(pr, flow))
            print("   %-4s 匹配率 %s   均值 %.3f"
                  % (nm, ["%.3f" % r for r in rates], sum(rates) / len(rates)))

    # 追加：整册对照（把 20 册全算上，只看正/逆序哪个更好）
    print("\n--- 全部册（取每册前 3000 字作探针，需匹配精校本） ---")
    for tag, d in (("CADAL", CAD), ("NLC", NLC)):
        fs = sorted(glob.glob(os.path.join(d, "*.txt")))
        seen = {}
        for f in fs:
            key = re.sub(r"^CADAL\d+\s*", "", os.path.basename(f))
            if key not in seen:
                seen[key] = f
        print("\n%s（%d 册）" % (tag, len(seen)))
        for key, f in sorted(seen.items(), key=lambda kv: kv[0]):
            pgs = pages_of(f)
            fwd, rev = flows(pgs)
            i = int(len(chen_trad) * 0.30)
            pr = chen_trad[i:i + 50]
            rf = greedy_match(pr, fwd)
            rr = greedy_match(pr, rev)
            best = "正序" if rf > rr else "逆序"
            print("   %-26s 正 %.3f  逆 %.3f  -> %s"
                  % (key[:26], rf, rr, best))


if __name__ == "__main__":
    main()
