# -*- coding: utf-8 -*-
"""提取扫描本目录页（p10/p11）的 32 回权威联句表 v3。

v2 的错误
---------
行聚类按 y 匹配，但**左右半叶的目录栏 y 坐标几乎相同**，
于是「左半叶的次联栏」和「右半叶的回号栏」被塞进同一行。
证据：p10 第 0 行同时出现 `第一回威神明...`（x=721，回号栏）
与 `第十四小解元避嫌...`（x=1169，另一半叶的回号栏）。

v3 的修正
---------
按 x 把栏分成**两个半叶**（x 中位分界），每个半叶**独立**做行聚类，
再把两个半叶的条目合并。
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


def split_halves(cols):
    """按 x 把栏分成右半叶 / 左半叶。"""
    xs = sorted(c["x1"] for c in cols)
    mid = (xs[0] + xs[-1]) / 2
    right = [c for c in cols if c["x1"] > mid]
    left = [c for c in cols if c["x1"] <= mid]
    return right, left


def cluster(cols, tol=26):
    rows = []
    for c in sorted(cols, key=lambda c: (c["y0"], -c["x1"])):
        hit = None
        for r in rows:
            if abs(r["y0"] - c["y0"]) <= tol:
                hit = r
                break
        if hit:
            hit["cols"].append(c)
        else:
            rows.append({"y0": c["y0"], "cols": [c]})
    for r in rows:
        r["cols"].sort(key=lambda c: -c["x1"])
    rows.sort(key=lambda r: r["y0"])
    return rows


def entries(page):
    """-> [(cands, head_text, tail_text, raw_num), ...]"""
    cols = IDX["pages"].get(str(page))
    if not cols:
        return []
    right, left = split_halves(cols)
    out = []
    for half in (right, left):
        for r in cluster(half):
            cs = r["cols"]
            if len(cs) < 2:
                continue
            a, b = cs[0], cs[1]
            if (a["x1"] - a["x0"]) < (b["x1"] - b["x0"]):
                a, b = b, a
            m = RE_HEAD.match(a["t"])
            if not m:
                continue
            out.append((candidates(m.group(1)), a["t"], b["t"], m.group(1)))
    return out


if __name__ == "__main__":
    rows = []
    for pg in (10, 11):
        rows.extend(entries(pg))
    print("提取到 %d 条目录条目" % len(rows))
    print()
    for i, (cands, a, b, raw) in enumerate(rows):
        cs = sorted(cands) if cands else []
        print("%2d 候选=%-18s 原=%-5s %-44s || %s"
              % (i, ",".join(map(str, cs)), raw, a[:44], b[:28]))
    json.dump([{"cands": sorted(c), "raw": raw, "head": a, "tail": b}
               for c, a, b, raw in rows],
              open(os.path.join(BASE, "work", "toc_rows.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n-> work/toc_rows.json")
