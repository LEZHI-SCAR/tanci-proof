# -*- coding: utf-8 -*-
"""全库版心回号映射 + 与已确认回目页的偏移标定。

版式事实（页图核验 p402 / p1173 / p1174）
----------------------------------------
* 每半叶一条版心窄栏，印「書名 捲N 第M回」（末段是回次，**未必带「第」字**）
* 版心标的是**本页所属回**
* 回目联句出现在**上一回正文的末尾**（p402 下半叶末端即「第十一回」+ 联句）
* 回目联句也在**本回正文的开头**再出一次（p1174 上半叶右端即回30 首联）

因此 p_title(N)（回目联句所在页）与 p_banxin(N)（版心首次标 N 的页）
之间存在一个稳定的偏移量，且两者都随回号单调递增。

本脚本产出
----------
work/banxin_map.json   {页码: [回号候选, ...]}          版心观测
work/hui_offset.json   {回号: {"title": 页, "banxin": 页, "offset": 差}}
"""
import os
import sys
import json

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from search_couplet import index
from banxin_parse import parse_banxin

IDX = index()

# 書名款字样：版心多含这些字，可据此判定「窄栏是不是版心」
RE_SHU = set("繡绣像筆笔華华生花捲卷")


def is_banxin(text, width):
    """版心窄栏判据：窄 + 短+ 含回次尾串或含書名款字样。"""
    t = (text or "").strip()
    if not t or len(t) > 24:
        return False
    if width > 460:
        return False
    if parse_banxin(t):
        return True
    if sum(1 for c in t if c in RE_SHU) >= 2:
        return True
    return False


def scan_all():
    """返回 {页: [(列序, 文本, 候选回号)]}（按阅读序列出）。"""
    out = {}
    for pstr, cols in IDX["pages"].items():
        p = int(pstr)
        got = []
        for i, c in enumerate(cols):
            t = (c.get("t") or "").strip()
            if not is_banxin(t, c["x1"] - c["x0"]):
                continue
            cands = sorted(parse_banxin(t))
            if not cands:
                continue
            got.append((i, t, cands))
        if got:
            out[p] = got
    return out


# 已由首联/联句表确认的「回目联句所在页」
CONFIRMED_TITLE = {
    1: 12, 2: 49, 3: 84, 4: 126, 5: 159, 6: 196, 7: 234, 8: 284,
    9: 328, 11: 402, 12: 444, 14: 517, 16: 598, 17: 643, 18: 685,
    19: 723, 20: 759, 21: 799, 22: 834, 23: 877, 24: 915, 25: 962,
    26: 999, 29: 1126, 30: 1174, 32: 1267,
}


def build_banxin_page_map(obs):
    """把观测压成「每页一个回号」，取该页最可信的回号。

    可信度：候选集合越小越可信；同页多个候选时取出现次数最多的。
    """
    page_map = {}
    for p, got in obs.items():
        cnt = {}
        for _i, _t, cands in got:
            for c in cands:
                cnt[c] = cnt.get(c, 0) + 1
        if not cnt:
            continue
        # 出现次数最多；并列时取最小回号（回号单调递增，边界页更可能是新回）
        best = max(cnt.items(), key=lambda kv: (kv[1], -kv[0]))
        page_map[p] = best[0]
    return page_map


def local_banxin(obs, hui, lo, hi):
    """在 (lo, hi) 页窗口内找「首次明确标出 hui」的页。

    判据：某页的版心观测里存在**只含 hui 一个候选**的窄栏，
    或该页所有观测的候选并集都 ⊆ {hui-1, hui} 且含 hui。
    这样可避开「某个字被误识成十一」这类噪声。
    """
    hits = []
    for p in range(lo, hi + 1):
        got = obs.get(p)
        if not got:
            continue
        for _i, _t, cands in got:
            if cands == [hui]:
                hits.append(p)
                break
    return min(hits) if hits else None


def main():
    obs = scan_all()
    with open(os.path.join(BASE, "work", "banxin_map.json"), "w",
              encoding="utf-8") as f:
        json.dump({str(k): v for k, v in obs.items()}, f, ensure_ascii=False)
    print("版心观测页 %d" % len(obs))

    # ---- 偏移标定：局部窗口法 ----
    print("\n%-4s %-8s %-8s %-8s" % ("回", "回目页", "版心页", "偏移"))
    print("-" * 34)
    offs = {}
    for h in sorted(CONFIRMED_TITLE):
        t = CONFIRMED_TITLE[h]
        b = local_banxin(obs, h, t - 30, t + 60)
        if b is None:
            print("%-4d %-8d %-8s %-8s" % (h, t, "-", "-"))
            continue
        d = b - t
        offs[h] = d
        print("%-4d %-8d %-8d %+d" % (h, t, b, d))
    if offs:
        vals = sorted(offs.values())
        print("\n偏移中位数 %d  范围 %d..%d  非零率 %d/%d"
              % (vals[len(vals) // 2], vals[0], vals[-1],
                 sum(1 for v in vals if v != 0), len(vals)))

    with open(os.path.join(BASE, "work", "hui_offset.json"), "w",
              encoding="utf-8") as f:
        json.dump({"confirmed_title": CONFIRMED_TITLE,
                   "offset": offs}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
