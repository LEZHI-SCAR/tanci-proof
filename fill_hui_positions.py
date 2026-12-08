# -*- coding: utf-8 -*-
"""补全《筆生花》全部 32 回的回目标题位置。

已知：
- 底稿里 135 处「第X回」形态 unit，其中约 14 处经首联校验确认为**回目标题**
- 其余是**版心**（每页都印当前回次）
- 另有 18 回在底稿里找不到独立回目 unit —— OCR 把回号与首联打散在同一 unit

补全策略：
1. 以 14 个高置信回目标题为锚点
2. 对缺失的回，在锚点之间用**首联定位**：在底稿里搜该回首联的字符集，
   命中行即为该回标题所在位置（回号可能与首联同行，或紧邻其上）
3. 用「回次单调递增」约束，保证不越界

产出 work/bsf_hui_positions.json: {回次: (页码, unit序号, 回目原文或None)}
"""
import os, sys, re, json, collections

BASE = os.path.dirname(os.path.abspath(__file__))
BA = os.path.join(BASE, "work", "book_base.json")
COUP = os.path.join(BASE, "work", "bsf_first_couplets.json")
OUT = os.path.join(BASE, "work", "bsf_hui_positions.json")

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
    pmap = {pg["p"]: pg for pg in pages}
    coup = {int(k): v for k, v in
            json.load(open(COUP, encoding="utf-8")).items()}

    # ---- 1) 高置信回目标题（首联校验） ----
    scored = json.load(open(os.path.join(BASE, "work", "bsf_real_hui_titles.json"),
                            encoding="utf-8"))
    anchors = {}
    for r in scored:
        if r["score"] >= 0.15 and r["hui"] and 1 <= r["hui"] <= 32:
            if r["hui"] not in anchors or r["score"] > anchors[r["hui"]]["score"]:
                anchors[r["hui"]] = r
    print("高置信回目标题 %d 个: %s" % (len(anchors), sorted(anchors)))
    for v in sorted(anchors):
        r = anchors[v]
        print("  第%2d回 p%04d u[%3d] %-10s (%.3f)"
              % (v, r["pno"], r["ui"], r["text"], r["score"]))

    # ---- 2) 对缺失回次，用首联在底稿中定位 ----
    missing = [v for v in range(1, 33) if v not in anchors]
    print()
    print("缺失回次 %d 个: %s" % (len(missing), missing))

    # 先建立页序索引：按页码升序、页内 unit 顺序，把所有 unit 串成一条流
    flow = []          # (pno, ui, text, han)
    for pg in pages:
        if pg["p"] <= 12:
            continue
        for i, u in enumerate(pg["u"]):
            flow.append((pg["p"], i, u, "".join(HAN.findall(u))))

    # 每个回次的搜索区间：由左右锚点的位置界定
    def flow_index(pno, ui):
        for k, f in enumerate(flow):
            if f[0] == pno and f[1] == ui:
                return k
        return None

    anchor_pos = {}
    for v, r in anchors.items():
        k = flow_index(r["pno"], r["ui"])
        if k is not None:
            anchor_pos[v] = k

    print()
    print("=== 缺失回次的首联定位 ===")
    found = {}
    for v in missing:
        cp = coup.get(v, "")
        if not cp:
            print("  第%2d回: 无权威首联" % v)
            continue
        lo = 0
        hi = len(flow)
        for a, k in anchor_pos.items():
            if a < v:
                lo = max(lo, k)
            elif a > v:
                hi = min(hi, k)
        # 在区间内按 3 字片段打分
        frags = [cp[i:i + 3] for i in range(0, max(1, len(cp) - 2))]
        hits = collections.Counter()
        for k in range(lo, hi):
            h = flow[k][3]
            if len(h) < 3:
                continue
            for fr in frags:
                if fr in h:
                    hits[k] += 1
        if not hits:
            print("  第%2d回: 区间[%d,%d) 内首联片段无命中" % (v, lo, hi))
            continue
        best = hits.most_common(6)
        print("  第%2d回 区间[%d,%d) 命中:" % (v, lo, hi))
        for k, sc in best:
            print("      p%04d u[%3d] 命中%d  %s"
                  % (flow[k][0], flow[k][1], sc, flow[k][2][:56]))
        found[v] = [(k, sc) for k, sc in best]

    json.dump(dict(anchors=anchors, found={str(k): v for k, v in found.items()}),
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print()
    print("已写:", OUT)


if __name__ == "__main__":
    main()
