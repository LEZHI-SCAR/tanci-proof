# -*- coding: utf-8 -*-
"""全库扫描「回目栏」：以回号（含讹误）开头的栏，一栏同时给出回号与联句。

为什么这样做
------------
此前把两件事分开做：
  (1) 用目录联句去正文里检索，定位回目页
  (2) 再在附近找「第N回」字样
问题是 OCR 把回号讹得厉害（「第三於一回」「第二十入回」「第十四小解元…」），
第 (2) 步经常落空；而第 (1) 步的联句在目录页 OCR 里也已被二次讹误。

实际上**回目栏本身**就是「第X回 + 首联」连写的（如 p402 c16
「第十一回為嚴親強遵鳳卜微吉兆喜蠟龍門」）。
所以只要扫出所有「以回号起头的栏」，
    * 回号：容错解析出候选集（banxin_parse.candidates）
    * 归属：用同一栏里的联句去比对目录首联，反查它是第几回
两路证据互为交叉，一次扫完全书。

产出 work/toc_heads.json
"""
import os
import re
import sys
import json

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from search_couplet import index
from banxin_parse import candidates

IDX = index()

# 回号容错字符集：数字 + 常见讹误字
DIGITS = "0-9零一二三四五六七八九十百千兩两士土吉於叶葉禁新無鐵計尺式代北是也勿兌心其玉王允丸凡几川州琳然大元"
RE_HEAD = re.compile(r"^[第]?([%s]{1,5})回" % DIGITS)


def scan():
    out = []
    for pstr, cols in IDX["pages"].items():
        p = int(pstr)
        for i, c in enumerate(cols):
            t = (c.get("t") or "").strip()
            if not t or len(t) < 3:
                continue
            m = RE_HEAD.match(t)
            if not m:
                continue
            cands = sorted(candidates(m.group(1)))
            if not cands:
                continue
            out.append({"page": p, "col": i, "x0": c["x0"], "x1": c["x1"],
                        "y0": c["y0"], "y1": c["y1"],
                        "head": m.group(0), "cands": cands,
                        "rest": t[m.end():], "full": t})
    return out


if __name__ == "__main__":
    rows = scan()
    with open(os.path.join(BASE, "work", "toc_heads.json"), "w",
              encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print("回目样式栏 %d 条" % len(rows))
    for r in rows:
        print("p%-5d c%-3d x[%5.0f,%5.0f] 回=%-14s 余=%s"
              % (r["page"], r["col"], r["x0"], r["x1"],
                 ",".join(map(str, r["cands"])), r["rest"][:40]))
