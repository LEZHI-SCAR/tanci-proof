# -*- coding: utf-8 -*-
"""阅读序下的 32 回定位器（严格版）。

关键版式事实（本次实测确认）
----------------------------
1. 一叶两半叶，上下排列，右起单栏。阅读序 = ry 升序（右起）。
2. **版心栏**与**回号栏**是同一种小字（约 20px/字），窄且短：
       版心：'紅像華生花捲一第二回' / '笨三十回' / '趙儀距生花安二〇第十二回'
       回号：'第於五回' / '第三十一回善周旋權光愛女…'
   区分：版心含**書名款**（像/生花/華生/花捲），回号栏不含。
3. **联句栏**用大字（约 28px/字），7 字，故 rx 跨度约 200、恰在回号栏之后。
4. 《全文整理》每回标题行 = 「第X回」+ 首联(7) + 次联(7)（部分回无联句）。

定位判据
--------
    回号栏 = 阅读序上「以 第X回 开头」且「不含書名款」的栏
    校验   = 其后一栏（大字联句栏）与《全文整理》首联的相似度
"""
import os, re, json, difflib, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pagecols import load_page, page_col_texts

BASE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(BASE, "work")
FULL = r"D:\文稿夹\新书\繡像筆生花-邱心如\繡像筆生花-全文整理.txt"

RE_SHU = re.compile(r"(像|生花|華生|花捲|花卷)")
RE_HUI_HEAD = re.compile(r"^第([0-9零一二三四五六七八九十百兩两]+)回")
RE_HUI_ANY = re.compile(r"第([0-9零一二三四五六七八九十百兩两]+)回")
FIX = {
    "士": "十", "土": "十", "吉": "十", "於": "十", "叶": "十", "葉": "十",
    "禁": "十", "新": "十", "無": "十", "鐵": "十", "計": "十", "元": "十",
    "千": "十", "尺": "八", "式": "八", "代": "八", "北": "八",
    "心": "七", "其": "七", "玉": "五", "然": "四", "川": "三", "州": "三",
    "琳": "三", "是": "八", "兒": "八", "笨": "第",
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


def sim(a, b):
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def load_titles():
    """《全文整理》-> {回号: {'c1':首联,'c2':次联,'line':标题行}}"""
    lines = [l.strip() for l in open(FULL, encoding="utf-8").read().split("\n")]
    out = {}
    for l in lines:
        m = re.match(r"^第([0-9零一二三四五六七八九十百]+)回[\u3000\s]*(.*)$", l)
        if not m:
            continue
        n = cn2int(m.group(1))
        if not n:
            continue
        rest = m.group(2)
        parts = [x for x in re.split(r"[\u3000\s]+", rest) if x]
        # 标题行的联句是 7 字为单位；无分隔时按 7 字切
        c1 = c2 = ""
        if parts:
            c1 = parts[0]
            c2 = parts[1] if len(parts) > 1 else ""
            if len(c1) > 10:          # 无分隔的长串：前 7 字为首联
                c1, c2 = c1[:7], c1[7:14]
        out[n] = {"c1": c1, "c2": c2, "line": l}
    return out


def scan(pages, titles):
    """全库找回号栏候选。"""
    cands = []
    for p in pages:
        items = load_page(p)
        if not items:
            continue
        for i, it in enumerate(items):
            t = (it.get("text") or "").strip()
            if not t or len(t) > 30:
                continue
            m = RE_HUI_HEAD.match(t)
            if not m:
                continue
            v = cn2int(m.group(1))
            if not v:
                continue
            nxt = ""
            if i + 1 < len(items):
                nx = items[i + 1]
                nxt = (nx.get("text") or "").strip()
                nx_rx = nx["rx1"] - nx["rx0"]
            else:
                nx_rx = 0
            # 联句栏判据：字号大（rx 跨度 >= 170）/ 字数 6-9
            is_verse = (6 <= len(nxt) <= 9) and nx_rx >= 160
            cands.append({
                "page": p, "col": i, "hui": v, "text": t,
                "nxt": nxt, "nxt_rx": nx_rx, "verse": is_verse,
                "shumei": bool(RE_SHU.search(t)),
                "sim_next": sim(titles.get(v, {}).get("c1", ""), nxt),
                "sim_tail": sim(titles.get(v, {}).get("c1", ""), t[m.end():]),
            })
    return cands


if __name__ == "__main__":
    titles = load_titles()
    print("《全文整理》标题 %d 回" % len(titles))
    for v in sorted(titles):
        print("  回%-3d c1=%r c2=%r" % (v, titles[v]["c1"], titles[v]["c2"]))
    json.dump({str(k): v for k, v in titles.items()},
              open(os.path.join(WORK, "full_titles.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    TOC = {10, 11}
    cands = scan([p for p in range(1, 1320) if p not in TOC], titles)
    print("\n回号栏候选 %d 个" % len(cands))
    json.dump(cands, open(os.path.join(WORK, "hui_col_cands.json"), "w",
                           encoding="utf-8"), ensure_ascii=False, indent=1)

    print()
    print("=" * 118)
    print("%-5s %-7s %-5s %-6s %-6s %-7s %s"
          % ("回", "页", "栏", "版心", "联句", "首联sim", "回号栏文本"))
    print("=" * 118)
    picked = {}
    for v in range(1, 33):
        cs = [c for c in cands if c["hui"] == v]
        # 优先级：非版心 > 是联句栏 > 首联相似度高 > 页码小
        for c in cs:
            c["score"] = (0 if not c["shumei"] else 1,
                          0 if c["verse"] else 1,
                          -max(c["sim_next"], c["sim_tail"]))
        cs.sort(key=lambda c: c["score"])
        if not cs:
            print("%-5d  -- 无候选 --" % v)
            continue
        c = cs[0]
        picked[v] = c
        print("%-5d %-7d %-5d %-6s %-6s %-7.3f %r"
              % (v, c["page"], c["col"], "是" if c["shumei"] else "否",
                 "是" if c["verse"] else "否",
                 max(c["sim_next"], c["sim_tail"]), c["text"][:28]))
        if len(cs) > 1:
            print("        备选: " + " | ".join(
                "p%d/c%d sh=%d v=%d sim=%.2f"
                % (x["page"], x["col"], x["shumei"], x["verse"],
                   max(x["sim_next"], x["sim_tail"])) for x in cs[1:4]))
    json.dump({str(k): v for k, v in picked.items()},
              open(os.path.join(WORK, "hui_pick_readorder.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
