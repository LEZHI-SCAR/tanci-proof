# -*- coding: utf-8 -*-
"""生成底稿级回号 patch（把 32 回的残骸回号规范化为独立成行的「第X回」）。

定位方法：**栏文本 -> 底稿单元** 直接映射
------------------------------------
OCR 的 item = 一栏（竖排一列，含若干竖行）；底稿把每栏再切成若干「单元」。
栏的首个单元必然是栏文本的前缀，故用前缀匹配即可反查栏在底稿中的位置，
完全绕开联句表（联句表至少有 6 处回号错位、2 处截断、1 处完全不同）。

回号残骸的三种形态
------------------
  A. 独立单元 `^第…回$`              -> 整单元改写为规范回号
  B. `^第…` 与「回」被切到两单元       -> 前单元改写为规范回号，后单元去掉首字「回」
  C. 单元以「回」开头                  -> 上一单元补成规范回号，本单元去掉首字「回」
  D. 完全缺失                          -> 在首联前插入规范回号

输出 work/hui_patch.json
"""
import os, re, json

BASE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(BASE, "work")
OCR = os.path.join(BASE, "ocr_cht")
CN = "零一二三四五六七八九"

# 已确认的「回首栏」（回 -> (页, 栏序)）；None 表示该回首回栏在 OCR 中缺失
CONFIRMED_COL = {
    1: (12, 3), 2: (49, 6), 3: (84, 24), 4: (126, 4), 5: (159, 11),
    6: (196, 25), 7: (234, 6), 8: (284, 10), 9: (328, 3), 10: (364, 22),
    11: (402, 16), 12: (444, 29), 13: (484, 27), 14: (517, 23),
    15: (563, 0), 16: (598, 14), 17: (643, 3), 18: (685, 29),
    19: (723, 29), 20: (759, 12), 21: (799, 3), 22: (834, 10),
    23: (877, 9), 24: (915, 22), 25: (962, 4), 26: (999, 9),
    27: (1037, 14), 29: (1126, 10), 31: (1220, 5), 32: (1267, 24),
}
# 首回栏完全缺失的两回：回28（版心跃变定页）、回30（《全文整理》首联定位）
#   -> 在该页首联单元之前插入
SPECIAL = {
    28: {"page": 1078, "insert_ui": 0, "basis": "版心跃变（页1078 下鱼尾印第二十八回）"},
    30: {"page": 1174, "insert_ui": 0, "basis": "《全文整理》首联「金榜題名望不難」"},
}


def int_to_cn(n):
    D = CN
    if n <= 0:
        return str(n)
    if n < 10:
        return D[n]
    if n < 20:
        return "十" + (D[n % 10] if n % 10 else "")
    if n < 100:
        s = D[n // 10] + "十"
        return s + (D[n % 10] if n % 10 else "")
    return str(n)


def han(s):
    return "".join(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]", s))


RE_HUI_FULL = re.compile(r"^第[^回]{0,6}回")
RE_HUI_HEAD = re.compile(r"^第[^回]{0,6}$")


def col_text(page, col):
    d = json.load(open(os.path.join(OCR, "p%04d.json" % page), encoding="utf-8"))
    return (d["items"][col].get("text") or "").strip()


def find_unit(page_units, text):
    """在底稿单元里找「栏文本起始单元」：单元文本是栏文本的前缀。"""
    t = han(text)
    for i, u in enumerate(page_units):
        s = han(str(u))
        if not s:
            continue
        if t.startswith(s) and len(s) >= 2:
            return i
    # 退化：取最长公共前缀
    best, bi = 0, -1
    for i, u in enumerate(page_units):
        s = han(str(u))
        n = 0
        while n < min(len(s), len(t)) and s[n] == t[n]:
            n += 1
        if n > best:
            best, bi = n, i
    return bi


def main():
    base = json.load(open(os.path.join(WORK, "book_base.json"), encoding="utf-8"))
    by_p = {int(p["p"]): p for p in base["pages"]}
    patch = {}

    print("=" * 112)
    print("%-4s %-7s %-8s %-9s %-34s %s"
          % ("回", "页", "首单元", "形态", "改前", "改后"))
    print("=" * 112)
    for v in range(1, 33):
        canon = "第%s回" % int_to_cn(v)
        if v in SPECIAL:
            sp = SPECIAL[v]
            p, ui = sp["page"], sp["insert_ui"]
            us = by_p[p]["u"]
            rep, ins = [], [[ui, canon]]
            form = "D插入"
            basis = sp["basis"]
        else:
            p, c = CONFIRMED_COL[v]
            ct = col_text(p, c)
            us = by_p[p]["u"]
            ui = find_unit(us, ct)
            basis = "栏%d %r" % (c, ct[:16])
            rep, ins = [], []
            prev = str(us[ui - 1]) if ui >= 1 else ""
            prev2 = str(us[ui - 2]) if ui >= 2 else ""
            head = han(ct)
            if head.startswith("第") and "回" in head:
                # 栏文本以「第…回」开头 -> 回号就在栏首
                m = RE_HUI_FULL.match(han(str(us[ui])))
                if m:
                    # 单元内含完整回号
                    rest = han(str(us[ui]))[m.end():]
                    if rest:
                        rep.append([ui, canon])
                        rep.append([ui + 1, rest])
                    else:
                        rep.append([ui, canon])
                    form = "A独立"
                else:
                    # 回号跨单元：第X 在本单元，「回」在下一单元
                    rep.append([ui, canon])
                    nxt = str(us[ui + 1]) if ui + 1 < len(us) else ""
                    if nxt.startswith("回"):
                        rep.append([ui + 1, nxt[1:]])
                    form = "B跨单元"
            elif prev.startswith("回"):
                rep.append([ui, canon])
                rep.append([ui - 1, prev[1:]])
                form = "C前一回"
            else:
                ins.append([ui, canon])
                form = "D插入"

        if rep or ins:
            patch.setdefault(p, {"replace": [], "insert": []})
            patch[p]["replace"].extend(rep)
            patch[p]["insert"].extend(ins)

        before = " | ".join(repr(str(us[k]))[:20] for k in
                            range(max(0, ui - 1), min(len(us), ui + 2)))
        after = "; ".join("ui%d=%r" % (k, t) for k, t in rep) + \
            ("; " if rep and ins else "") + \
            "; ".join("ui%d<插 %r>" % (k, t) for k, t in ins)
        print("回%-3d %-7d %-8d %-9s %-34s %s" % (v, p, ui, form, before[:34], after))

    json.dump(patch, open(os.path.join(WORK, "hui_patch.json"), "w",
                          encoding="utf-8"), ensure_ascii=False, indent=1)
    nrep = sum(len(x["replace"]) for x in patch.values())
    nins = sum(len(x["insert"]) for x in patch.values())
    print()
    print("改写 %d 处, 插入 %d 处, 涉及 %d 页 -> work/hui_patch.json"
          % (nrep, nins, len(patch)))


if __name__ == "__main__":
    main()
