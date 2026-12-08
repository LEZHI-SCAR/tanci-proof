# -*- coding: utf-8 -*-
"""解析扫描本目录页（p10/p11），得到 32 回的权威「回号 + 首联 + 次联」。

版式（实测）
------------
目录页是**两栏对读**（每半叶一栏，行列交错）：
  * 奇数行：回号 + 首联（约 15-20 字），如 `第三回平山堂才抒短錦宜凉館艷集革花`
  * 偶数行：次联（约 13-14 字），如 `文少霞求婚淑媛薑顯仁愛灣嬌娃`
两栏的 x 范围不同（左栏 x~275-757，右栏 x~820-1298），据此可区分。

难点：OCR 把回号里的数字认错（`第十四小解元...` 少了「回」、
`第大風天冰心...`、`第子三回...`、`第十二一回...`）。
因此回号解析必须容忍，且**用回号递增顺序 + 版心交叉**来定序。
"""
import os, sys, json, re
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from search_couplet import index
from banxin_parse import candidates

IDX = index()


def page_rows(page):
    """把一页栏按「行」聚类（y 相同即同一行），每行按 x 降序（右起）排序。"""
    cols = IDX["pages"].get(str(page))
    if not cols:
        return []
    rows = []
    for c in sorted(cols, key=lambda c: (c["y0"], -c["x1"])):
        placed = False
        for r in rows:
            if abs(r["y0"] - c["y0"]) <= 30:
                r["cols"].append(c)
                placed = True
                break
        if not placed:
            rows.append({"y0": c["y0"], "cols": [c]})
    for r in rows:
        r["cols"].sort(key=lambda c: -c["x1"])
    rows.sort(key=lambda r: r["y0"])
    return rows


RE_HEAD = re.compile(r"^第([0-9零一二三四五六七八九十百千兩两士土吉於叶葉禁新無鐵計尺式代北是也勿兌心其玉王允丸凡几川州琳然大元]{0,3})回?")


def parse_toc(page):
    """-> [(左栏文本, 右栏文本), ...] 按行"""
    out = []
    for r in page_rows(page):
        cs = r["cols"]
        if len(cs) < 2:
            continue
        # 该行最右的宽栏 = 回号+首联；其左的窄栏 = 次联
        wide = max(cs, key=lambda c: c["x1"] - c["x0"])
        others = [c for c in cs if c is not wide]
        # 次联 = others 中 x 较小（更左）且窄的那个
        narrow = min(others, key=lambda c: c["x1"]) if others else None
        out.append((wide["t"], narrow["t"] if narrow else "", wide, narrow))
    return out


if __name__ == "__main__":
    for pg in (10, 11):
        print("=" * 100)
        print("### p%d" % pg)
        for i, (a, b, wa, nb) in enumerate(parse_toc(pg)):
            print("  %2d  x=%4.0f/%4.0f  %-46s || %s"
                  % (i, wa["x1"], nb["x1"] if nb else 0, a[:46], b[:30]))
