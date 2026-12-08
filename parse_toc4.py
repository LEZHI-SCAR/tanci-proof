# -*- coding: utf-8 -*-
"""提取扫描本目录页（p10/p11）的 32 回权威联句表 v4 —— 几何配对修正。

几何真相（实测 p10/p11 全部栏）
------------------------------
页面被 x 中线分成**两个半叶**，各有独立的目录栏。每半叶内：

  回号+首联栏（宽，w≈450-485）   次联栏（窄，w≈355-415）
  x ∈ [260, 760] 或 [808, 1290]   x ∈ [285, 660] 或 [830, 1200]

**同一 y 上、同一半叶内**的一宽一窄 = 同一回的两联。

关键点：两个半叶的 x 区间**交错重叠**（回号栏 260-760 / 次联栏 285-660；
或 回号栏 808-1290 / 次联栏 830-1200），
所以必须用「半叶归属 + 同行」两条件，不能只看 x 大小。

回号 OCR 讹误：`第十四`（少「回」）、`第子三回`（十三）、`第大風天`（第六）、
`第十二一回`（十二）、`第二十入回`（二十八）、`第三於一回`（三十一）、
`第一七回`（十七）、`第二於四回`（二十四）、`第二十一1回`（二十二）。
"""
import os, sys, json, re
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from search_couplet import index
from banxin_parse import candidates

IDX = index()

RE_HEAD = re.compile(
    r"^第([0-9零一二三四五六七八九十百千兩两士土吉於叶葉禁新無鐵計尺式代北"
    r"是也勿兌心其玉王允丸凡几川州琳然大元]{1,3})回?")


def halves(cols):
    """按 x 间隙把栏分成两个半叶。用 1D 聚类（间隙 > 120 即分界）。"""
    xs = sorted(set(round(c["x0"]) for c in cols))
    if len(xs) < 2:
        return [cols]
    gaps = [(xs[i + 1] - xs[i], i) for i in range(len(xs) - 1)]
    gaps.sort(reverse=True)
    cut = gaps[0][1]
    split = (xs[cut] + xs[cut + 1]) / 2
    return [[c for c in cols if c["x0"] < split],
            [c for c in cols if c["x0"] >= split]]


def pair_entries(cols):
    """半叶内按 y 同行配对宽栏(回号+首联) 与 窄栏(次联)。

    实测：同一回的两栏 y 相差约 30-36px（回号栏 y=248、次联栏 y=283），
    而**相邻两回**的 y 间距约 36px。因此单纯按 y 聚类会串行。
    解法：**先按 y 排序逐栏成对**（偶数索引=回号栏，奇数=次联栏），
    再用「宽窄交替」校验。
    """
    out = []
    cs = sorted(cols, key=lambda c: (c["y0"], -c["x1"]))
    # 回号栏（宽）与次联栏（窄）交替出现
    i = 0
    while i + 1 < len(cs):
        a, b = cs[i], cs[i + 1]
        wa, wb = a["x1"] - a["x0"], b["x1"] - b["x0"]
        if wa < wb:
            a, b = b, a
            wa, wb = wb, wa
        m = RE_HEAD.match(a["t"])
        if m:
            out.append((candidates(m.group(1)), a["t"], b["t"], m.group(1)))
            i += 2
            continue
        # 回号栏 OCR 丢了「第」或整行损坏 -> 跳过本行，但步进 1
        i += 1
    return out


def extract():
    entries = []
    for pg in (10, 11):
        cols = IDX["pages"].get(str(pg), [])
        for half in halves(cols):
            entries.extend(pair_entries(half))
    return entries


if __name__ == "__main__":
    rows = extract()
    print("提取到 %d 条目录条目\n" % len(rows))
    for i, (cands, a, b, raw) in enumerate(rows):
        cs = sorted(cands) if cands else []
        print("%2d 候选=%-16s 原=%-5s %-42s || %s"
              % (i, ",".join(map(str, cs)), raw, a[:42], b[:26]))
    json.dump([{"cands": sorted(c), "raw": raw, "head": a, "tail": b}
               for c, a, b, raw in rows],
              open(os.path.join(BASE, "work", "toc_rows.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n-> work/toc_rows.json")
