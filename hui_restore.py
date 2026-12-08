# -*- coding: utf-8 -*-
"""《繡像筆生花》回目标题行恢复（v6 完整版，含集成调用）。

问题
----
成品《繡像筆生花-機械校對版.txt》只有 31 个回目，缺第 13 回（缺号区间 12~14）。
逐层排查后定位到：**回目标题行在底稿里从来不是干净的一行「第X回」**，
而是各种被 OCR 弄坏的形态：

    回12  p444  '第十二'        <- 「回」字被 OCR 丢掉
    回13  p484  '葉十川回'      <- 「三」误识为「川」
    回15  p557  '原至親一回'    <- 版心行，'十五' 误识为 '至親'
    回21  p799  '第二吉一回'    <- 「十」误识为「吉」
    回22  p834  '然11回'        <- 「二」误识为 '11'
    回23  p879  '城11十1回'
    回24  p915  '第二於四回'    <- 「十」误识为「於」
    回26  p999  '銑11十回'
    回30  p1173 '笨三十回'      <- 「第」误识为「笨」
    回32  p1267 '第三十二一'    <- 「回」误识为「一」
    回28  p1084 (无载体)        <- 回号行被完全吞掉

所以 `_is_title_unit`（要求整行严格是「第X回」）对它们全部失配。

恢复策略（六层，逐层放宽）
--------------------------
L1  **纯回号行**：整行严格匹配「第X回」且回号 == 权威回号
    （注意区分「他回重出」——如回2 的起始页 p49 上有 '第一回'）
L2  **版心回号行**：行内含「第X回」，回号 == 该页权威回号
    （权威映射来自三源交叉验证，独立性够强；实测 32 处一致 / 2 处不一致）
L3  **误识回号行**：行短(<=6) + 以「回」结尾 + 含数字，
    且若能解析出回号则必须 == 权威回号
L4  **相邻页误识回号行**：同上但在起始页 ±3 页内
    （版心在页中央，OCR 可能把它读到相邻页）
L5  **缺字残缺行**：整行几乎全是数字（'回'字被丢），
    且解析出的数值与权威回号相差 <= 2
L6  **无载体**：起始页上完全找不到 -> 在起始页**首位插入**回目标题行
    （竖排版式里回目标题必在该回第一行）

本模块提供：
  diagnose()  -> 逐回诊断，打印层级分布
  plan()      -> {回号: (层级, 页号, 单元下标)} 写入 work/hui_restore_plan.json
"""
import os
import re
import json
import collections

RE_HUI = re.compile(r"第([0-9一二三四五六七八九十百零两]+)回")
RE_NUM = re.compile(r"[0-9一二三四五六七八九十百零两]")

_CN_DIG = {"零": 0, "〇": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
           "六": 6, "七": 7, "八": 8, "九": 9}


def cn_to_int(s):
    if not s:
        return -1
    if s.isdigit():
        return int(s)
    if "百" in s:
        a, b = s.split("百")
        hi = _CN_DIG.get(a, 1) if a else 1
        return hi * 100 + (cn_to_int(b) if b else 0)
    if "十" in s:
        a, b = s.split("十")
        hi = _CN_DIG.get(a, 1) if a else 1
        lo = _CN_DIG.get(b, 0) if b else 0
        return hi * 10 + lo
    v = 0
    for c in s:
        if c not in _CN_DIG:
            return -1
        v = v * 10 + _CN_DIG[c]
    return v


def int_to_cn(n):
    D = "零一二三四五六七八九"
    if n <= 0:
        return str(n)
    if n < 10:
        return D[n]
    if n < 20:
        return "十" + (D[n % 10] if n % 10 else "")
    if n < 100:
        s = D[n // 10] + "十"
        return s + (D[n % 10] if n % 10 else "")
    s = D[n // 100] + "百"
    r = n % 100
    if r == 0:
        return s
    if r < 10:
        return s + "零" + D[r]
    return s + int_to_cn(r)


def looks_like_hui_row(text, max_len=6):
    """L3/L4 判据：短 + 以「回」结尾 + 含数字。"""
    s = text.strip()
    if not s or len(s) > max_len:
        return False
    if not s.endswith("回"):
        return False
    return bool(RE_NUM.search(s[:-1]))


def looks_like_hui_tail(text, max_len=5):
    """L5 判据：丢掉「回」字的残缺回号行。"""
    s = text.strip()
    if not s or len(s) > max_len or s.endswith("回"):
        return False
    n_num = sum(1 for c in s if RE_NUM.match(c))
    if n_num < 1:
        return False
    return n_num >= len(s) - 1


def hui_tail_value(text):
    """从残缺行里尽力解析回号数值；解析不出返回 -1。"""
    s = text.strip()
    for i in range(len(s)):
        tail = s[i:]
        j = len(tail)
        while j > 0 and RE_NUM.match(tail[j - 1]):
            j -= 1
        seg = tail[j:]
        if not seg:
            continue
        v = cn_to_int(seg)
        if v > 0:
            return v
        m = re.search(r"(\d{1,3})$", tail)
        if m:
            return int(m.group(1))
        break
    return -1


def build_plan(book_base, hui_authority, verbose=True):
    """-> {回号: (层级, 页号, 单元下标)}"""
    pages = {p["p"]: p for p in book_base["pages"]}
    starts, vals = hui_authority.load_map()
    plan = {}
    for pno, hui in zip(starts, vals):
        p = pages.get(pno)
        if not p:
            continue
        u = p["u"]

        # L1
        l1 = l1_wrong = None
        for ui, t in enumerate(u):
            s = t.strip()
            m = RE_HUI.match(s)
            if not m:
                continue
            if cn_to_int(m.group(1)) == hui:
                l1 = (ui, s)
                break
            if l1_wrong is None:
                l1_wrong = (ui, s)
        if l1:
            plan[hui] = ("L1", pno, l1[1])
            if verbose:
                print("%-4d %-7d %-6s %-26s L1" % (hui, pno, "p%d" % pno, l1[1]))
            continue

        # L2
        l2 = None
        for ui, t in enumerate(u):
            s = t.strip()
            m = RE_HUI.search(s)
            if not m or cn_to_int(m.group(1)) != hui:
                continue
            if not (hui_authority.RE_SHUMEI_SHU.search(s)
                    or hui_authority.RE_JUAN.match(s)):
                continue
            l2 = (ui, s)
            break
        if l2:
            plan[hui] = ("L2", pno, l2[1])
            if verbose:
                print("%-4d %-7d %-6s %-26s L2" % (hui, pno, "p%d" % pno, l2[1]))
            continue

        # L3
        l3 = None
        for ui, t in enumerate(u):
            s = t.strip()
            if not looks_like_hui_row(s):
                continue
            m = RE_HUI.search(s)
            if m:
                v = cn_to_int(m.group(1))
                if v > 0 and v != hui:
                    continue
            l3 = (ui, s)
            break
        if l3:
            plan[hui] = ("L3", pno, l3[1])
            if verbose:
                print("%-4d %-7d %-6s %-26s L3" % (hui, pno, "p%d" % pno, l3[1]))
            continue

        # L5（先于 L4：残缺行比跨页更可信）
        l5 = None
        for ui, t in enumerate(u):
            s = t.strip()
            if not looks_like_hui_tail(s):
                continue
            v = hui_tail_value(s)
            if v <= 0 or abs(v - hui) > 2:
                continue
            l5 = (ui, s)
            break
        if l5:
            plan[hui] = ("L5", pno, l5[1])
            if verbose:
                print("%-4d %-7d %-6s %-26s L5" % (hui, pno, "p%d" % pno, l5[1]))
            continue

        # L4（相邻页 ±3）
        #   额外约束：**载体页的权威回号必须 == 本回号**。
        #   反例（实测）：回23 在起始页 p877 上的回号行被完全吞掉，
        #   而在 p879 找到的 '城11十1回' 其实是**回24 的版心**
        #   （'二十四' 被误识），若采用会把回24 的页污染成回23。
        l4 = None
        for off in range(1, 4):
            for p2 in (pno - off, pno + off):
                p2p = pages.get(p2)
                if not p2p:
                    continue
                if hui_authority.hui_of_page(int(p2)) != hui:
                    continue          # 载体页不属于本回 -> 不采用
                for ui, t in enumerate(p2p["u"]):
                    s = t.strip()
                    if not looks_like_hui_row(s):
                        continue
                    m = RE_HUI.search(s)
                    if m:
                        v = cn_to_int(m.group(1))
                        if v > 0 and v != hui:
                            continue
                    l4 = (p2, ui, s)
                    break
                if l4:
                    break
            if l4:
                break
        if l4:
            plan[hui] = ("L4", l4[0], l4[2])
            if verbose:
                print("%-4d %-7d %-6s %-26s L4" % (hui, pno, "p%d" % l4[0], l4[2]))
            continue

        # L6：无载体 -> 起始页首位插入
        plan[hui] = ("L6", pno, "")
        if verbose:
            print("%-4d %-7d %-6s %-26s L6 首位插入"
                  % (hui, pno, "p%d" % pno, "(无载体)"))
    return plan


def main():
    import importlib.util
    BASE = r"D:\Program Files\WorkBuddy\bshtmp"
    spec = importlib.util.spec_from_file_location(
        "hui_authority", os.path.join(BASE, "hui_authority.py"))
    ha = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ha)
    bb = json.load(open(os.path.join(BASE, "work", "book_base.json"),
                        encoding="utf-8"))
    plan = build_plan(bb, ha)
    cnt = collections.Counter(v[0] for v in plan.values())
    print("\n层级分布:", dict(cnt))
    print("覆盖回数: %d" % len(plan))
    with open(os.path.join(BASE, "work", "hui_restore_plan.json"),
              "w", encoding="utf-8") as f:
        json.dump({str(k): list(v) for k, v in plan.items()},
                  f, ensure_ascii=False, indent=1)
    print("-> work/hui_restore_plan.json")


if __name__ == "__main__":
    main()
