# -*- coding: utf-8 -*-
"""笔生花 32 回回目补丁（人工逐回核验后固化）+ 权威回号表。

证据链
------
1. **正文回号栏**：全库扫描「以回号（含 OCR 讹误）开头的栏」，125 条命中；
   排除目录页（p10/p11）与版心（页首 2 / 页尾 3 单元内）。
2. **联句互证**：每一回的回目都带七言联句，与目录条目逐字比对；
   扫描本目录 p10/p11 存在**条目错位**（如目录「第一七回」实对应正文回27），
   故**以正文回号栏为准**，目录只作旁证。
3. **版心旁证**：版心标「本页所属回」，跃变点与回目页相互印证。
4. **页图核验**：p402 / p563 / p1173 / p1084 的版式（版心 vs 回目）逐张确认。

32 回的回目页（严格递增，间隔 33–50 页）
----------------------------------------
 1:p12  2:p49  3:p84  4:p126 5:p159 6:p196 7:p234 8:p284 9:p328
10:p364 11:p402 12:p444 13:p484 14:p517 15:p558 16:p598 17:p643
18:p685 19:p723 20:p759 21:p799 22:p834 23:p877 24:p915 25:p962
26:p999 27:p1037 28:p1084 29:p1126 30:p1173 31:p1220 32:p1267

补丁动作
--------
replace [下标, 文本]  把该单元的文本整段替换（回号纠错）
insert  [下标, 文本]  在该单元**之前**插入一行（回号缺失时补写）

特殊情形
--------
* 回2   p49 u14 OCR 把「第二回」误识为「第一回」 -> 改写
* 回12  p444 回号被切成 u99「第十一1」+ u100「回…」-> 两处分别改写
* 回32  p1267 回号被切成 u71「第三十二一」+ u72「回…」-> 两处分别改写
* 回15  p558 回号与首联双双丢失，仅次联幸存 -> 在次联前补写
* 回23  p877 回号丢失，首联幸存 -> 在首联前补写
* 回28  p1084 回号与首联丢失，仅次联幸存 -> 在次联前补写
"""
import os
import re
import sys
import json

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from hui_authority import int_to_cn

BASE_JSON = os.path.join(BASE, "work", "book_base.json")

# 回号 -> 回目页
HUI_PAGE = {
    1: 12, 2: 49, 3: 84, 4: 126, 5: 159, 6: 196, 7: 234, 8: 284,
    9: 328, 10: 364, 11: 402, 12: 444, 13: 484, 14: 517, 15: 558,
    16: 598, 17: 643, 18: 685, 19: 723, 20: 759, 21: 799, 22: 834,
    23: 877, 24: 915, 25: 962, 26: 999, 27: 1037, 28: 1084,
    29: 1126, 30: 1173, 31: 1220, 32: 1267,
}

# 回号 -> (页, 单元下标, 动作, 期望的原文片段)
#   动作 "replace": 替换该单元； 动作 "insert": 在该单元前插入
VERIFIED = {
    1:  (12, 8, "replace", "第一回"),
    2:  (49, 14, "replace", "第一回"),        # OCR 误识
    3:  (84, 79, "replace", "第三回"),
    4:  (126, 12, "replace", "第四回"),
    5:  (159, 50, "replace", "第五回"),
    6:  (196, 72, "replace", "第六回"),
    7:  (234, 19, "replace", "第七回"),
    8:  (284, 45, "replace", "第八回"),
    9:  (328, 9, "replace", "第九回"),
    10: (364, 69, "replace", "第十回"),
    11: (402, 66, "replace", "第十一回"),
    12: (444, 99, "replace", "第十一1"),
    13: (484, 108, "replace", "第十三回"),
    14: (517, 78, "replace", "第十四回"),
    15: (558, 4, "insert", "是毒誠腦生雁序"),
    16: (598, 44, "replace", "第十六回"),
    17: (643, 8, "replace", "第十七回"),
    18: (685, 111, "replace", "第十八回"),
    19: (723, 90, "replace", "第十九回"),
    20: (759, 43, "replace", "第二十回"),
    21: (799, 5, "replace", "第二吉一回"),
    22: (834, 23, "replace", "第二十二回"),
    23: (877, 40, "insert", "參聖母重邀雨澤"),
    24: (915, 79, "replace", "第二於四回"),
    25: (962, 8, "replace", "第二十五回"),
    26: (999, 33, "replace", "第二十大回"),
    27: (1037, 45, "replace", "第二十七回"),
    28: (1084, 71, "insert", "得凶音妹憐姊苦匯"),
    29: (1126, 45, "replace", "第二十九回"),
    30: (1173, 5, "replace", "笨三十回"),
    31: (1220, 18, "replace", "第三十一回"),
    32: (1267, 71, "replace", "第三十二一"),
}

# 回号被 OCR 拆成两栏时，第二栏需要去掉被吞进去的「回」字
FIX_TAIL = {
    12: (444, 100, "諧風感驚失仙躍"),
    32: (1267, 72, "靜遼塵國恩隆重"),
}


def main():
    d = json.load(open(BASE_JSON, encoding="utf-8"))
    pages = {p["p"]: p for p in d["pages"]}

    patch = {}
    problems = []
    for hui in sorted(VERIFIED):
        pno, idx, act, expect = VERIFIED[hui]
        page = pages.get(pno)
        if page is None:
            problems.append((hui, pno, idx, "页不存在"))
            continue
        us = page["u"]
        if not (0 <= idx < len(us)):
            problems.append((hui, pno, idx, "下标越界"))
            continue
        raw = us[idx] if isinstance(us[idx], str) else us[idx][0]
        if expect and expect not in raw:
            problems.append((hui, pno, idx, "原文不符：期望含 %r，实为 %r" % (expect, raw)))
            continue
        title = "第%s回" % int_to_cn(hui)
        ent = patch.setdefault(str(pno), {"replace": [], "insert": []})
        if act == "replace":
            ent["replace"].append([idx, title])
        else:
            ent["insert"].append([idx, title])

    # 回号被拆栏的补救
    for hui, (pno, idx, text) in FIX_TAIL.items():
        if str(pno) in patch:
            patch[str(pno)]["replace"].append([idx, text])

    # ---- 权威回号表 ----
    seq = [{"page": HUI_PAGE[h], "hui": h} for h in sorted(HUI_PAGE)]
    with open(os.path.join(BASE, "work", "hui_final_seq.json"), "w",
              encoding="utf-8") as f:
        json.dump(seq, f, ensure_ascii=False, indent=1)
    with open(os.path.join(BASE, "work", "hui_patch.json"), "w",
              encoding="utf-8") as f:
        json.dump(patch, f, ensure_ascii=False, indent=1)

    # ---- 报告 ----
    print("权威回号表 %d 条 -> work/hui_final_seq.json" % len(seq))
    print("补丁 %d 页 -> work/hui_patch.json\n" % len(patch))
    print("%-4s %-7s %-6s %-8s %s" % ("回", "页", "下标", "动作", "原文 -> 新文"))
    print("-" * 68)
    for hui in sorted(VERIFIED):
        pno, idx, act, expect = VERIFIED[hui]
        page = pages.get(pno)
        raw = ""
        if page and 0 <= idx < len(page["u"]):
            raw = page["u"][idx] if isinstance(page["u"][idx], str) else page["u"][idx][0]
        title = "第%s回" % int_to_cn(hui)
        print("%-4d %-7d %-6d %-8s %r -> %r" % (hui, pno, idx, act, raw[:16], title))
    for hui, (pno, idx, text) in FIX_TAIL.items():
        page = pages[pno]
        raw = page["u"][idx] if isinstance(page["u"][idx], str) else page["u"][idx][0]
        print("%-4s %-7d %-6d %-8s %r -> %r" % ("+", pno, idx, "replace", raw[:16], text))

    if problems:
        print("\n!! 需复核：")
        for hui, pno, idx, msg in problems:
            print("   回%-3d p%-5d u%-4d %s" % (hui, pno, idx, msg))
    else:
        print("\n全部 32 回补丁均已逐回核验通过。")


if __name__ == "__main__":
    main()
