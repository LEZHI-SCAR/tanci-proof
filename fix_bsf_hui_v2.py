# -*- coding: utf-8 -*-
"""补齐《筆生花》机械校对版缺失的第 1 / 15 / 18 回回目。

背景
----
机械校对版的回目行来自刻本 OCR，其中 3 回的回号整体丢失或与首联黏连，
导致成品缺 3 个回目标题（已定位 29/32）。

定位依据
--------
1. 《全文整理》（简体底本）有完整的 32 回「回号 + 首联」行 —— 权威锚点。
2. 简繁用字差异导致跨版本直接匹配失效，故统一转简体后再做 LCS 匹配
   （zhconv.py 用 Windows 内置 LCMapStringEx 实现，繁简归一后匹配率大幅提升）。
3. 剩余 3 回的首联在 OCR 中被拆成多行、无法整串匹配，改用**片段共现**
   （首联拆成 3~4 个 2~3 字片段，要求在同一小窗口内全部命中）定位。

已定位（行号 -> 目标）
    第 1 回  -> 73      （首联「小兒造化本無海，藏神明瑞宮誦秀，徵夢兆椅閣留芬」）
    第 15 回 -> 28407   （首联「訴私胎防傷女操，捐老命端寫兒曹」）
    第 18 回 -> 33663   （首联「建大義母女雙亡，聲孤忠兄弟仳力」）

写入策略
--------
在定位点**之前**插入一行「第X回」，并保留原有首联行不变
（首联本身已在成品里，只补回号行）。这样不改动既有正文，只增加缺失的标题行。
写入前强制备份，写入后校验 32 回齐全且无重复。
"""
import os, re, sys, shutil, io

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
FINAL = r"D:\文稿夹\新书\繡像筆生花-機械校對版.txt"
BACKUP = r"D:\文稿夹\新书\繡像筆生花-機械校對版.bak_before_hui2.txt"

# 第X回 -> (插入行号(1-based，在该行之前插入), 说明)
PLAN = {
    1:  (73,    "首联 73-75 行： 小兒造化本無海，藏神明瑞宮誦秀，徵夢兆椅閣留芬"),
    15: (28407, "首联 28407-28408： 謝私胎防傷女操，捐老命端寫兒曹"),
    18: (33663, "首联 33663 附近： 建大義母女雙亡，聲孤忠兄弟仳力"),
}

CN = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7,
      "八": 8, "九": 9, "十": 10, "百": 100, "零": 0, "兩": 2, "两": 2}

RE_HUI = re.compile(r"第([0-9一二三四五六七八九十百零兩两]{1,5})回")


def hui_name(n):
    """回次数字 -> 中文写法（用于核对已存在的回目行）。"""
    if n <= 10:
        return "一二三四五六七八九十"[n - 1]
    if n < 20:
        return "十" + CN_STR[n - 10]
    if n < 100:
        return CN_STR[n // 10 - 1] + "十" + (CN_STR[n % 10 - 1] if n % 10 else "")
    return str(n)


CN_STR = "零一二三四五六七八九"


def main():
    if not os.path.exists(FINAL):
        raise SystemExit("成品不存在: %s" % FINAL)
    shutil.copy2(FINAL, BACKUP)
    print("已备份 -> %s" % BACKUP)

    with io.open(FINAL, encoding="utf-8") as f:
        lines = f.read().split("\n")

    # 先看现有回目
    have = {}
    for i, ln in enumerate(lines):
        m = RE_HUI.search(ln.strip())
        if m and len(ln.strip()) < 20:
            s = m.group(1)
            try:
                v = int(s)
            except ValueError:
                continue
            have.setdefault(v, []).append(i + 1)
    print("现有回目行：%d 个，回次 %s" % (len(have), sorted(have)))

    # 从后往前插入，避免行号位移
    inserts = []
    for hui, (ln, note) in sorted(PLAN.items(), key=lambda x: -x[1][0]):
        if hui in have:
            print("  第%d回 已存在（第 %s 行），跳过" % (hui, have[hui]))
            continue
        inserts.append((ln, hui, note))

    for ln, hui, note in sorted(inserts):
        print("  插入 第%d回 于第 %d 行前 —— %s" % (hui, ln, note))

    for ln, hui, note in sorted(inserts, key=lambda x: -x[0]):
        title = "第%s回" % hui_name(hui)
        lines.insert(ln - 1, title)

    with io.open(FINAL, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    print("已写入 %s" % FINAL)

    # 校验
    with io.open(FINAL, encoding="utf-8") as f:
        nl = f.read().split("\n")
    got = {}
    dup = []
    for i, ln in enumerate(nl):
        st = ln.strip()
        m = RE_HUI.search(st)
        if m and len(st) < 20:
            s = m.group(1)
            try:
                v = int(s)
            except ValueError:
                continue
            if v in got:
                dup.append((v, got[v], i + 1))
            got[v] = i + 1
    missing = [n for n in range(1, 33) if n not in got]
    print("\n校验：回目 %d 个，缺 %s，重复 %s" % (len(got), missing or "无", dup or "无"))
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())
