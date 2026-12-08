# -*- coding: utf-8 -*-
"""用权威首联在《機械校對版》中定位缺失回目的插入行。

策略（吸取前几版教训）：
1. 权威首联（简体底本）转简体，与成品（繁体）一起比较
2. 每回首联切成多个 **3 字片段**，用倒排索引找所有出现位置
3. 一个回的首联往往被 OCR 打散成几个片段落在**同一行或相邻行**
4. 评分 = 落在同一行/邻域内的片段数（命中数），取最高分行
5. 结合**单调性约束**：第 N 回的位置必须在第 N-1 回与第 N+1 回之间

已插入的回号行本身带「第X回」字样，是最可靠的锚点，
可以逐段夹逼，把搜索限制在窄区间内。

产出 work/bsf_insert_points.json
"""
import os, sys, io, re, json, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from zhconv import to_simplified

FINAL = r"D:\文稿夹\新书\繡像筆生花-機械校對版.txt"
COUP = os.path.join(BASE, "work", "bsf_first_couplets.json")
OUT = os.path.join(BASE, "work", "bsf_insert_points.json")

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


def frags(h, n=3):
    """把首联切成 n 字片段（去重叠太多）。"""
    h = h[:14]
    out = []
    for i in range(0, len(h) - n + 1):
        out.append(h[i:i + n])
    return out


def main():
    raw = io.open(FINAL, encoding="utf-8").read().split("\n")
    simp = [to_simplified(l) for l in raw]
    # 每行只留汉字，做片段倒排
    line_han = ["".join(HAN.findall(s)) for s in simp]

    coup = json.load(open(COUP, encoding="utf-8"))
    coup = {int(k): v for k, v in coup.items()}

    # 已有回号行（独占或黏连都算锚点）
    anchors = {}
    for i, ln in enumerate(simp):
        m = RE_HUI.search(ln.strip())
        if m:
            v = cv(m.group(1))
            if 1 <= v <= 32:
                anchors.setdefault(v, []).append(i + 1)
    print("已有回号锚点回次:", sorted(anchors))

    # 倒排索引：片段 -> 行号列表
    inv = collections.defaultdict(list)
    for li, h in enumerate(line_han):
        if len(h) < 3:
            continue
        for j in range(len(h) - 2):
            inv[h[j:j + 3]].append(li)

    # 需要定位的回：目标 10,21,23,28（真正没有回号行的）
    # 也把 14/26/31 作为对照（它们的回号黏在行尾）
    TARGET = [10, 21, 23, 28, 14, 26, 31]

    result = {}
    for v in TARGET:
        if v not in coup:
            print("第%d回：无权威首联，跳过" % v)
            continue
        fs = frags(coup[v])
        # 片段命中行
        hits = {}
        for f in fs:
            for li in inv.get(f, []):
                hits.setdefault(li, []).append(f)
        if not hits:
            print("第%d回：首联片段无命中（%s）" % (v, "".join(fs)))
            continue

        # 邻域聚合：把 ±2 行内也算
        agg = collections.Counter()
        for li, fl in hits.items():
            for d in range(-2, 3):
                agg[li + d] += len(fl)

        # 夹逼区间：由已知的相邻回号行限定
        lo, hi = 0, len(raw)
        prev = [a for a in anchors.get(v - 1, [])]
        nxt = [a for a in anchors.get(v + 1, [])]
        if prev:
            lo = max(prev)
        if nxt:
            hi = min(nxt)
        if lo >= hi:
            # 夹逼失败则全范围
            lo, hi = 0, len(raw)

        cand = [(sc, li) for li, sc in agg.items() if lo <= li + 1 <= hi]
        cand.sort(reverse=True)
        print()
        print("=" * 62)
        print("第%d回  首联=%s" % (v, coup[v]))
        print("  片段: %s" % " / ".join(fs))
        print("  夹逼区间: 行 %d - %d" % (lo, hi))
        if not cand:
            print("  区间内无候选")
            continue
        for sc, li in cand[:6]:
            print("  候选 行%-7d 命中分 %-3d | %s" % (li + 1, sc, raw[li][:72]))
        result[v] = dict(couplet=coup[v], lo=lo, hi=hi,
                         cand=[(sc, li + 1) for sc, li in cand[:8]])

    json.dump(result, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print()
    print("已写:", OUT)


if __name__ == "__main__":
    main()
