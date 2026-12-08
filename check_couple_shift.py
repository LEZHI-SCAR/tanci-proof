# -*- coding: utf-8 -*-
"""系统校验：回号行与其后首联的对应关系。

对成品中每个「独占回号行」，检查其后 1–4 行是否匹配
权威首联表里的**本回**首联，还是**下一回**首联。
由此判定是否存在整体错位。

同时输出每个回的首联在成品中的实际位置（用于确定缺失回号的插入点）。
"""
import os, sys, io, re, json, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from zhconv import to_simplified

FINAL = r"D:\文稿夹\新书\繡像筆生花-機械校對版.txt"
COUP = os.path.join(BASE, "work", "bsf_first_couplets.json")
OUT = os.path.join(BASE, "work", "bsf_couple_pos.json")

CN = "零一二三四五六七八九"
RE_HUI = re.compile(r"^第([0-9一二三四五六七八九十百零兩两]{1,5})回\s*$")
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


def score(a, b):
    """字符集合 Jaccard 相似度（对 OCR 错字鲁棒）"""
    if not a or not b:
        return 0.0
    A, B = set(a), set(b)
    return len(A & B) / len(A | B)


def main():
    raw = io.open(FINAL, encoding="utf-8").read().split("\n")
    simp = [to_simplified(l) for l in raw]
    han = ["".join(HAN.findall(s)) for s in simp]

    coup = {int(k): v for k, v in
            json.load(open(COUP, encoding="utf-8")).items()}

    # 1) 找独占回号行
    hui_rows = {}
    for i, s in enumerate(simp):
        m = RE_HUI.match(s.strip())
        if m:
            v = cv(m.group(1))
            if 1 <= v <= 32:
                hui_rows.setdefault(v, i + 1)

    print("独占回号行 %d 个: %s" % (len(hui_rows), sorted(hui_rows)))
    print()

    # 2) 每个回：其后 6 行里哪一行最像权威首联
    print("=" * 74)
    print("回号行 -> 首联 位置判定")
    print("=" * 74)
    print("%-6s %-8s %-7s %-7s %-7s  %s" % ("回", "回号行", "本回最佳", "下回最佳", "偏移", "首联实际行"))
    positions = {}
    for v in sorted(hui_rows):
        hr = hui_rows[v]
        best_same, best_next = (0, 0, None), (0, 0, None)
        for d in range(1, 7):
            li = hr - 1 + d
            if li >= len(han):
                break
            w = han[li][:16]
            if not w:
                continue
            cs = score(w, coup.get(v, "")[:16])
            cn = score(w, coup.get(v + 1, "")[:16])
            if cs > best_same[0]:
                best_same = (cs, d, li + 1)
            if cn > best_next[0]:
                best_next = (cn, d, li + 1)
        off = best_next[1] if best_next[0] > best_same[0] else 0
        flag = "  <== 错位!" if off else ""
        print("%-6d %-8d %-7.3f %-7.3f %-7s  %s%s"
              % (v, hr, best_same[0], best_next[0], off or "-",
                 han[best_same[2] - 1][:30] if best_same[2] else "-", flag))
        positions[v] = dict(hui_row=hr, couplet_row=best_same[2],
                            s_same=best_same[0], s_next=best_next[0],
                            shift=off)

    json.dump(positions, open(OUT, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print()
    print("已写:", OUT)


if __name__ == "__main__":
    main()
