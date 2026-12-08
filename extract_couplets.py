# -*- coding: utf-8 -*-
"""从《全文整理》提取 32 回的权威首联（回目联句）。

《全文整理》的正文回目行格式：「第十四回 送行少霞别明往香士生」
（第X回 + 首联在同一行）。

产出 work/bsf_first_couplets.json: {回号: [上联, 下联]}
"""
import os, io, re, json

BASE = os.path.dirname(os.path.abspath(__file__))
FULL = r"D:\文稿夹\新书\繡像筆生花-全文整理.txt"
OUT = os.path.join(BASE, "work", "bsf_first_couplets.json")

CN = "零一二三四五六七八九"
RE_HUI = re.compile(r"第([0-9一二三四五六七八九十百零兩两]{1,5})回")
HAN = re.compile(r"[㐀-䶿一-鿿]")


def cv(s):
    if s.isdigit():
        return int(s)
    if len(s) == 1:
        return CN.index(s) if s in CN else 0
    if s.count("十") == 1:
        a, b = s.split("十", 1)
        return (CN.index(a) if a else 1) * 10 + (CN.index(b) if b else 0)
    return 0


def main():
    L = io.open(FULL, encoding="utf-8", errors="ignore").read().split("\n")
    out = {}
    for i, ln in enumerate(L):
        st = ln.strip()
        m = RE_HUI.match(st)
        if not m:
            continue
        v = cv(m.group(1))
        if not (1 <= v <= 32):
            continue
        rest = st[m.end():].strip()
        han = "".join(HAN.findall(rest))
        if len(han) < 4:
            continue
        # 首联通常 14 字（7+7），取前 14
        out.setdefault(v, []).append(dict(line=i + 1, raw=st[:60], han=han[:16]))

    print("提取到 %d 回的首联" % len(out))
    res = {}
    for v in sorted(out):
        best = max(out[v], key=lambda d: len(d["han"]))
        res[v] = best["han"]
        print("  第%2d回  (行%5d)  %s" % (v, best["line"], best["han"]))

    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print()
    print("缺:", [v for v in range(1, 33) if v not in res])
    print("已写:", OUT)


if __name__ == "__main__":
    main()
