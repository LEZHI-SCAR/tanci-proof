# -*- coding: utf-8 -*-
"""提取扫描本目录页（p10/p11）的 32 回权威联句表。

版式（实测确认）
----------------
目录页 = 一叶两半叶。每半叶的目录栏**独立竖排**：
  * 宽栏（w≈450-480）：`第X回` + 首联（约 15-20 字）
  * 窄栏（w≈355-365）：次联（约 13-14 字）
两者 x 相隔约 570（半个页宽），构成「回号栏 + 次联栏」的对读。

行序：右半叶的行先（x 大），左半叶的行后 —— 但**每半叶内部**自上而下。
从 p10 看：
  x≈1285 的行：第11、12、13、14、15、16 回 …
  x≈720 的行：第1、2、3、4、5、6、7、8 回 …
所以右半叶排的是**后一半回次**，左半叶排的是**前一半回次**，
整体仍是回1…回32 顺序，只是被分成两段。

回号 OCR 讹误（实测）：`第十四`（少「回」）、`第子三回`（十三）、
`第大風天`（第六）、`第十二一回`（十二）、`第二十入回`（二十八）、
`第三於一回`（三十一）、`第一七回`（十七）。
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


def rows_of(page):
    cols = IDX["pages"].get(str(page))
    if not cols:
        return []
    rows = []
    for c in sorted(cols, key=lambda c: (c["y0"], -c["x1"])):
        hit = None
        for r in rows:
            if abs(r["y0"] - c["y0"]) <= 26:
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


def extract(page):
    """-> [(回号候选集, 首联栏文本, 次联栏文本), ...]"""
    out = []
    for r in rows_of(page):
        cs = r["cols"]
        if len(cs) < 2:
            continue
        a, b = cs[0], cs[1]
        wa, wb = a["x1"] - a["x0"], b["x1"] - b["x0"]
        # 宽栏 = 回号+首联；窄栏 = 次联
        if wa < wb:
            a, b = b, a
            wa, wb = wb, wa
        m = RE_HEAD.match(a["t"])
        if not m:
            continue
        cands = candidates(m.group(1))
        out.append((cands, a["t"], b["t"], m.group(1)))
    return out


if __name__ == "__main__":
    rows = []
    for pg in (10, 11):
        rows.extend(extract(pg))
    print("提取到 %d 条目录条目" % len(rows))
    print()
    # 按回号排序；OCR 讹误用「目录出现顺序」辅助纠正
    for i, (cands, a, b, raw) in enumerate(rows):
        cs = sorted(cands) if cands else []
        print("%2d  候选=%-16s 原=%-4s %-46s || %s"
              % (i, ",".join(map(str, cs)), raw, a[:46], b[:30]))
    json.dump([{"cands": sorted(c), "raw": raw, "head": a, "tail": b}
               for c, a, b, raw in rows],
              open(os.path.join(BASE, "work", "toc_rows.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n-> work/toc_rows.json")
