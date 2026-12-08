# -*- coding: utf-8 -*-
"""为剩余 6 回（1/10/15/18/28/30）用「回次边界 + 版心回号」定位。

原理：
- 底稿里每页版心都印着当前回次 -> **某一页的版心回号 = 该页所属的回**
- 因此「从第 N 回版心变为第 N+1 回版心」的那一页，就是第 N+1 回的起始页
- 真正的回目标题就在该页的**开头几个 unit**

做法：
1. 统计每页的版心回号（取该页出现的、最可能的回次）
2. 按页序扫描，找出回次**跳变点** -> 即新回起始页
3. 在起始页的前 5 个 unit 内找「第X回」残片；找不到则以该页首 unit 为回目行

产出 work/bsf_hui_boundaries.json
"""
import os, re, json, collections

BASE = os.path.dirname(os.path.abspath(__file__))
BA = os.path.join(BASE, "work", "book_base.json")
OUT = os.path.join(BASE, "work", "bsf_hui_boundaries.json")

CN = "零一二三四五六七八九"
DIGIT_FIX = {"吉": "十", "士": "十", "土": "十", "於": "十", "千": "十",
             "丗": "卅", "廿": "二十", "弍": "二", "弎": "三", "弌": "一",
             "元": "九", "尺": "九", "允": "九", "外": "九", "丸": "九",
             "式": "八", "大": "六", "公": "六", "其": "七", "兮": "三"}
PAT = re.compile(r"第([0-9一二三四五六七八九十百零兩两吉丗廿卅元尺允外式大公其兮丸]{1,6})回")
# 版心串特征：含书名/卷次
BANXIN = re.compile(r"生花|華生|花捲|花安|花托|花祐|花龍|花榮|像筆生|繡像|捲[一二三四五六七八九十]|捲[鼠]",
                     re.IGNORECASE)


def cv(s):
    s = "".join(DIGIT_FIX.get(c, c) for c in s)
    if s.isdigit():
        return int(s)
    if "卅" in s:
        a = s.replace("卅", "")
        return 30 + (cv(a) if a else 0)
    if len(s) == 1:
        return CN.index(s) if s in CN else 0
    if s.count("十") == 1:
        a, b = s.split("十", 1)
        av = CN.index(a) if a and a in CN else 1
        bv = CN.index(b) if b and b in CN else 0
        return av * 10 + bv
    return 0


def main():
    d = json.load(open(BA, encoding="utf-8"))
    pages = [p for p in d["pages"] if p["p"] > 12]

    # 每页的版心回号（取该页出现次数最多的回次）
    page_hui = {}
    for pg in pages:
        cnt = collections.Counter()
        for u in pg["u"]:
            s = u.strip()
            for m in PAT.finditer(s):
                v = cv(m.group(1))
                if not (1 <= v <= 32):
                    continue
                # 版心判定：整行含书名/卷次，或该行长且含多个字符
                rest = s.replace(m.group(0), "")
                if BANXIN.search(rest) or len(s) > 8:
                    cnt[v] += 1
        if cnt:
            page_hui[pg["p"]] = cnt.most_common(1)[0][0]

    print("有版心回号的页: %d / %d" % (len(page_hui), len(pages)))

    # 按页序找跳变
    prev = None
    boundaries = {}
    for pg in pages:
        pno = pg["p"]
        if pno not in page_hui:
            continue
        h = page_hui[pno]
        if prev is not None and h != prev[1]:
            # 回次从 prev[1] 变为 h -> 新回 h 的起始页
            if h not in boundaries:
                boundaries[h] = pno
            print("  回次 %2d -> %2d  跳变页 p%04d (p%04d 上版心=%d)"
                  % (prev[1], h, pno, prev[0], prev[1]))
        prev = (pno, h)

    print()
    print("=== 各回起始页 ===")
    for v in range(1, 33):
        print("  第%2d回 起始页 %s" % (v, ("p%04d" % boundaries[v]) if v in boundaries else "未检出"))

    # 为缺失的 6 回，打印起始页的前 8 个 unit
    print()
    print("=== 缺失 6 回的起始页开头 unit ===")
    pmap = {p["p"]: p for p in pages}
    for v in (1, 10, 15, 18, 28, 30):
        pno = boundaries.get(v)
        if pno is None:
            print("第%2d回: 无起始页" % v)
            continue
        pg = pmap[pno]
        print("第%2d回 p%04d:" % (v, pno))
        for i in range(0, min(8, len(pg["u"]))):
            print("    u[%2d] %s" % (i, pg["u"][i][:74]))

    json.dump({str(k): v for k, v in boundaries.items()},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print()
    print("已写:", OUT)


if __name__ == "__main__":
    main()
