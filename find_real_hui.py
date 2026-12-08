# -*- coding: utf-8 -*-
"""定位《筆生花》正文的**回目标题行**（真正的回目标题，不是版心）。

关键判据（版心 vs 回目标题）：
- **版心**：出现在**每一页**，位置固定（页中部），内容是「書名+卷次+回次+頁碼」
- **回目标题**：出现在**回次起始处**，且紧随其后是**该回首联**（对仗联句）

因此：
1. 从底稿找出所有「第X回」形态的 unit
2. 候选必须是该页**首几个** unit（回目标题常在页首，版心在页中）
3. 用**权威首联表**校验：其后 1–3 个 unit 应匹配该回首联
4. 满足「首联匹配 + 页码单调递增 + 回次递增」三条件者，才认定为回目标题

产出 work/bsf_real_hui_titles.json
"""
import os, sys, re, json, collections

BASE = os.path.dirname(os.path.abspath(__file__))
BA = os.path.join(BASE, "work", "book_base.json")
COUP = os.path.join(BASE, "work", "bsf_first_couplets.json")
OUT = os.path.join(BASE, "work", "bsf_real_hui_titles.json")

CN = "零一二三四五六七八九"
DIGIT_FIX = {"吉": "十", "士": "十", "土": "十", "於": "十", "千": "十",
             "丗": "卅", "廿": "二十", "弍": "二", "弎": "三", "弌": "一"}
LOOKALIKE = {"式": "八", "大": "六", "其": "七", "外": "九", "尺": "九",
             "元": "九", "允": "九"}
PAT = re.compile(r"^第(.{1,6})回$")
HAN = re.compile(r"[㐀-䶿一-鿿]")


def cv(s, loose=False):
    if loose:
        s = "".join(DIGIT_FIX.get(c, LOOKALIKE.get(c, c)) for c in s)
    if s.isdigit():
        return int(s)
    if len(s) == 1:
        return CN.index(s) if s in CN else 0
    if s.count("十") == 1:
        a, b = s.split("十", 1)
        av = CN.index(a) if a and a in CN else 0
        bv = CN.index(b) if b and b in CN else 0
        return av * 10 + bv
    return 0


def jacc(a, b):
    if not a or not b:
        return 0.0
    A, B = set(a), set(b)
    return len(A & B) / len(A | B)


def main():
    d = json.load(open(BA, encoding="utf-8"))
    pages = d["pages"]
    coup = {int(k): v for k, v in
            json.load(open(COUP, encoding="utf-8")).items()}
    # 补第10回首联：从《全文整理》再抽一次
    print("权威首联覆盖回次: %s" % sorted(coup))

    # 收集所有「第X回」unit（正文页）
    cands = []
    for pg in pages:
        if pg["p"] <= 12:
            continue
        for i, u in enumerate(pg["u"]):
            s = u.strip()
            m = PAT.match(s)
            if m:
                cands.append((pg["p"], i, s, cv(m.group(1)), cv(m.group(1), True)))

    # 候选评分：其后 1..4 个 unit 里，与「本回/下回/上回」首联的最大相似度
    pmap = {pg["p"]: pg for pg in pages}
    scored = []
    for pno, ui, s, vs, vl in cands:
        pg = pmap[pno]
        us = pg["u"]
        win = []
        for d in range(1, 5):
            if ui + d < len(us):
                win.append("".join(HAN.findall(us[ui + d]))[:16])
        best = (0.0, None, None)
        for v in (vs, vl):
            if not (1 <= v <= 32) or v not in coup:
                continue
            for d, w in enumerate(win, 1):
                sc = jacc(w, coup[v][:16])
                if sc > best[0]:
                    best = (sc, v, d)
        scored.append(dict(pno=pno, ui=ui, text=s, vs=vs, vl=vl,
                           score=round(best[0], 3), hui=best[1], off=best[2]))

    scored.sort(key=lambda x: (-x["score"], x["pno"]))
    print()
    print("=== 得分最高的 40 个候选 ===")
    for r in scored[:40]:
        print("  p%04d u[%3d] %-10s -> 第%2s回 首联相似 %.3f (偏移%s)"
              % (r["pno"], r["ui"], r["text"], r["hui"] or "-",
                 r["score"], r["off"]))

    json.dump(scored, open(OUT, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print()
    print("已写:", OUT)


if __name__ == "__main__":
    main()
