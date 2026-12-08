# -*- coding: utf-8 -*-
"""提取扫描本目录页（p10/p11）的 32 回权威联句表 v5 —— 宽窄配对修正。

v4 的错误
---------
按「相邻两栏配对」把「回号+首联」和**下一回**的次联配在了一起。
实测右半叶 p10：
    y174 w286 '第九回奉聯露權充小婢'        <- 回9 回号+首联（此栏偏窄，首联被 OCR 截短）
    y207 w335 '南北關雙雙得意訒東西隔舒爺荃' <- 回9 次联
    y246 w362 '第十四小解元避嫌斂卧人港點哉' <- 回10 回号+首联（窄！）
    y281 w382 '運仙機乘空妙舞逞素志位性胡電'  <- 回10 次联

v5 的规则
---------
1. 逐栏按 y 排序。
2. 遇到「以回号开头」的栏 -> 开启一条新条目（回号+首联）。
3. 其后**紧邻**的非回号栏 -> 该条的次联。
4. 回号 OCR 可能缺「第」或缺「回」，此时该栏不算回号栏，
   但如果它与前一条回号栏宽度相近且文本长度 12-16，仍可能是回号+首联
   —— 这类靠「同半叶内回号递增」在后续步骤统一纠正。

实测「宽窄」并不可靠（回9、回10 的回号栏也窄），故以「回号正则」为准。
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
    xs = sorted(set(round(c["x0"]) for c in cols))
    if len(xs) < 2:
        return [cols]
    gaps = sorted(((xs[i + 1] - xs[i], i) for i in range(len(xs) - 1)),
                  reverse=True)
    cut = gaps[0][1]
    split = (xs[cut] + xs[cut + 1]) / 2
    return [[c for c in cols if c["x0"] < split],
            [c for c in cols if c["x0"] >= split]]


def entries_of_half(cols):
    cs = sorted(cols, key=lambda c: (c["y0"], -c["x1"]))
    out = []
    cur = None
    for c in cs:
        t = c["t"]
        m = RE_HEAD.match(t)
        if m:
            cur = {"cands": sorted(candidates(m.group(1))), "raw": m.group(1),
                   "head": t, "tail": "", "head_y": c["y0"],
                   "head_w": c["x1"] - c["x0"]}
            out.append(cur)
        elif cur is not None and not cur["tail"]:
            cur["tail"] = t
    return out


def extract():
    ents = []
    for pg in (10, 11):
        cols = IDX["pages"].get(str(pg), [])
        for half in halves(cols):
            ents.extend(entries_of_half(half))
    return ents


if __name__ == "__main__":
    rows = extract()
    print("提取到 %d 条\n" % len(rows))
    for i, e in enumerate(rows):
        print("%2d 候选=%-14s 原=%-5s %-44s || %s"
              % (i, ",".join(map(str, e["cands"])), e["raw"],
                 e["head"][:44], e["tail"][:26]))
    json.dump(rows, open(os.path.join(BASE, "work", "toc_rows.json"), "w",
                         encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n-> work/toc_rows.json")
