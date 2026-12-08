# -*- coding: utf-8 -*-
"""《筆生花》回目补全：基于**底稿 unit 级**的回目信息重建成品。

重大发现（本轮）：
成品 txt 里只剩 25 个独占回号行，是因为**构建阶段把底稿 unit 里的
回目行合并/丢弃了**。而底稿 work/book_base.json 里 **30 回的回目
unit 都完整存在**（第 1–23、25–27、29–32 回），只有第 24、28 回缺。

因此正确做法不是「往成品里插行」，而是：
1. 从底稿找出每回的回目 unit（含 OCR 错字，如「第二吉一回」= 第二十一回）
2. 从原始页面文本 pages/*.txt 补齐第 24、28 回
3. **在成品上按位置改写**：把该 unit 对应的成品行改为独立回目行，
   并把回号校正为规范中文数字

关键：成品行与底稿 unit 是**一一对应**的（构建时按序输出），
所以可以用「底稿 unit 序号」反查成品行号。

产出 work/bsf_hui_fix_plan.json
"""
import os, io, re, json, sys

BASE = os.path.dirname(os.path.abspath(__file__))
SRC = r"D:\文稿夹\新书\繡像筆生花-機械校對版.txt"
BA = os.path.join(BASE, "work", "book_base.json")
OUT = os.path.join(BASE, "work", "bsf_hui_fix_plan.json")

CN = "零一二三四五六七八九"
FIXCH = {"吉": "十", "士": "十", "土": "十", "丗": "卅", "廿": "二十", "卌": "卌"}
RE_HUI = re.compile(r"^第([0-9一二三四五六七八九十百零兩两吉丗廿卅士土]{1,6})回")


def cv(s):
    s = "".join(FIXCH.get(c, c) for c in s)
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


def int_to_cn(n):
    if n <= 10:
        return "十" if n == 10 else CN[n]
    if n < 20:
        return "十" + CN[n - 10]
    if n < 100:
        return CN[n // 10] + "十" + (CN[n % 10] if n % 10 else "")
    return str(n)


def main():
    # 1) 底稿里所有回号 unit
    d = json.load(open(BA, encoding="utf-8"))
    pages = d["pages"]
    hits = []          # (回次, 页码, unit序号, 原文)
    for pg in pages:
        for i, u in enumerate(pg["u"]):
            s = u.strip()
            m = RE_HUI.match(s)
            if m:
                v = cv(m.group(1))
                if 1 <= v <= 32:
                    hits.append([v, pg["p"], i, s])
    # 目录页(p10/p11)的回目与正文回目要区分：正文回目所在页 > 12
    body_hits = [h for h in hits if h[1] > 12]
    toc_hits = [h for h in hits if h[1] <= 12]
    print("底稿回号 unit: 正文 %d 条, 目录 %d 条" % (len(body_hits), len(toc_hits)))
    by_hui = {}
    for v, p, i, s in body_hits:
        by_hui.setdefault(v, []).append((p, i, s))
    print("正文覆盖回次: %s" % sorted(by_hui))
    print("缺: %s" % [v for v in range(1, 33) if v not in by_hui])
    print()
    for v in sorted(by_hui):
        p, i, s = by_hui[v][0]
        # 该页内该 unit 的上下文（首联在下一 unit）
        pg = next(x for x in pages if x["p"] == p)
        nxt = pg["u"][i + 1] if i + 1 < len(pg["u"]) else ""
        print("  第%2d回 p%04d u[%3d]  %-12s 下一unit: %s"
              % (v, p, i, s[:12], nxt[:34]))

    json.dump(dict(body=body_hits, toc=toc_hits),
              open(os.path.join(BASE, "work", "bsf_hui_units_base.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
