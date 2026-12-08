# -*- coding: utf-8 -*-
"""决定性实验：版心回次标「本回」还是「下一回」？

方法
----
对连续页区间，列出每页的**窄栏**（版心候选：含書名款 或 短小回号样）
及其解析出的回号，观察回号随页的跳变点与「回首栏页」的关系。

若版心标本回 -> 跳变页 = 回号栏所在页
若版心标下一回 -> 跳变页 = 回号栏所在页 - 1
"""
import os, re, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pagecols import load_page

BASE = os.path.dirname(os.path.abspath(__file__))
RE_SHU = re.compile(r"(像|生花|華生|花捲|花卷|花．|花·)")
RE_HUI = re.compile(r"第([0-9零一二三四五六七八九十百兩两]+)回")
FIX = {
    "士": "十", "土": "十", "吉": "十", "於": "十", "叶": "十", "葉": "十",
    "禁": "十", "新": "十", "無": "十", "鐵": "十", "計": "十", "元": "十",
    "千": "十", "尺": "八", "式": "八", "代": "八", "北": "八",
    "心": "七", "其": "七", "玉": "五", "然": "四", "川": "三", "州": "三",
    "琳": "三", "是": "八", "兒": "八", "笨": "第", "11": "十一",
    "1": "一", "2": "二", "3": "三", "4": "四", "5": "五",
    "6": "六", "7": "七", "8": "八", "9": "九", "l": "一",
    "〇": "零", "○": "零",
}
CN = "零一二三四五六七八九"


def cn2int(s):
    s = "".join(FIX.get(c, c) for c in s)
    if not s or not all(ch in CN or ch == "十" for ch in s):
        return None
    total = cur = 0
    for ch in s:
        if ch == "十":
            cur = (cur or 1) * 10
            total += cur
            cur = 0
        else:
            cur = CN.index(ch)
    return total + cur


def scan_range(a, b):
    print("=" * 100)
    print("页 栏 rx跨度  ry区间   字数 解析  文本")
    for p in range(a, b + 1):
        items = load_page(p)
        if not items:
            continue
        for i, it in enumerate(items):
            t = (it.get("text") or "").strip()
            if not t:
                continue
            w = it["rx1"] - it["rx0"]
            nch = len(t)
            shu = bool(RE_SHU.search(t))
            m = RE_HUI.search(t)
            v = cn2int(m.group(1)) if m else None
            # 窄栏 = 版心 / 回号栏 / 联句栏（都是短竖行）
            narrow = w < 160
            if not (shu or v or narrow):
                continue
            tag = []
            if shu:
                tag.append("书名款")
            if v:
                tag.append("回=%d" % v)
            if narrow:
                tag.append("窄")
            print("p%-5d c%-3d rx跨度%5d ry[%4.0f,%4.0f] %3d字  %-16s %r"
                  % (p, i, w, it["ry0"], it["ry1"], nch, ",".join(tag), t))


if __name__ == "__main__":
    a = int(sys.argv[1]) if len(sys.argv) > 1 else 1215
    b = int(sys.argv[2]) if len(sys.argv) > 2 else 1225
    scan_range(a, b)
