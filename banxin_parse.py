# -*- coding: utf-8 -*-
"""版心回次解析（强化版）。

要点
----
1. 鱼尾文字**不一定有「第」字**：`笨三十回`、`川十回`、`第二於九回` 都可能出现，
   所以不能只靠 `第..回` 正则。
2. 一栏鱼尾可能包含「書名款 + 捲次 + 回次」三段，回次在**末段**。
3. 页码（如 `三十二`）在窄栏里但不含「回」，需排除。
4. OCR 数字混淆：於/士/吉 -> 十，尺/式 -> 八，心/其 -> 七，玉 -> 五，
   大 -> 六或八，允/丸/凡 -> 九，川/州 -> 三，然 -> 四，1 -> 二。
"""
import os, sys, re

CN = "零一二三四五六七八九"
# 混淆字 -> 可能的读法。值可以是：
#   单字符（数码位）      如 "玉"->"五"
#   "十"/"百"/"千" 标记   如 "士"->"十"
#   元组（多候选）
CONF_DIGIT = {
    "士": ("十",), "土": ("十",), "吉": ("十",), "於": ("十",),
    "叶": ("十",), "葉": ("十",), "禁": ("十",), "新": ("十",),
    "無": ("十",), "鐵": ("十",), "計": ("十",), "千": ("千",),
    "尺": ("八",), "式": ("八",), "代": ("八",), "北": ("八",),
    "是": ("八",), "也": ("八",), "勿": ("八",), "兌": ("八",),
    "心": ("七",), "其": ("七",), "玉": ("五",), "王": ("五",),
    "允": ("九",), "丸": ("九",), "凡": ("九",), "几": ("九",),
    "川": ("三",), "州": ("三",), "琳": ("三",), "然": ("四",),
    "大": ("六", "八"), "元": ("九", "二"),
}
RE_TAIL = re.compile(r"([0-9零一二三四五六七八九十百千兩两士土吉於叶葉禁新無鐵計尺式代北是也勿兌心其玉王允丸凡几川州琳然大元]{1,4})回\s*$")


def _p(chars):
    tot = sec = num = 0
    for ch in chars:
        if ch in "零〇":
            continue
        if ch == "十":
            sec += (num or 1) * 10
            num = 0
        elif ch == "百":
            sec += (num or 1) * 100
            num = 0
        elif ch == "千":
            sec += (num or 1) * 1000
            num = 0
        else:
            num = CN.index(ch)
    return tot + sec + num


def candidates(s):
    """数字串 -> 候选整数集合（可跳过一位，容忍 OCR 多字/缺字）。"""
    if not s:
        return set()
    if s.isdigit():
        try:
            return {int(s)}
        except Exception:
            return set()
    opts = []
    for ch in s:
        if ch in "十百千":
            opts.append(("m", ch))
        elif ch in CN and ch not in "零〇":
            opts.append(("d", (CN.index(ch),)))
        elif ch in CONF_DIGIT:
            opts.append(("c", CONF_DIGIT[ch]))
        elif ch in "零〇":
            opts.append(("s", ()))
        else:
            opts.append(("s", ()))
    out = set()

    def rec(i, chars):
        if i == len(opts):
            try:
                v = _p(chars)
                if 0 < v < 60:
                    out.add(v)
            except ValueError:
                pass
            return
        kind, vals = opts[i]
        if kind == "m":
            rec(i + 1, chars + [vals])
        elif kind == "d":
            rec(i + 1, chars + [CN[vals[0]]])
            rec(i + 1, chars)          # 跳过该位
        elif kind == "c":
            for v in vals:
                rec(i + 1, chars + [v])
            rec(i + 1, chars)
        else:
            rec(i + 1, chars)

    rec(0, [])
    return out


def parse_banxin(text):
    """鱼尾栏文本 -> 回号候选集合（空集 = 该栏是页码/书名款而非回次）。"""
    t = (text or "").strip()
    if not t:
        return set()
    m = RE_TAIL.search(t)
    if not m:
        return set()
    return candidates(m.group(1))
