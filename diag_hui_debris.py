# -*- coding: utf-8 -*-
"""诊断：底稿中每一回的「回号残骸 + 首联锚点」实际分布。

目的
----
上一轮用 p8 重跑 build_book4 后，成品回号从 32 个掉到 18 个。查因：
  * 底稿 book_base.json 的 33 个回起始页里，只有 18 页含**规范**回号单元
    （形如「第五回」）；其余 14 页的回号被 OCR 读坏或拆散，例如
        回12 页444 -> '第十一1' + '回諧風感驚失仙躍'（拆成两单元且数字错）
        回21 页799 -> '第二吉一回'（数字错）
        回24 页915 -> '第二於四回'
        回26 页999 -> '第二十大回'
        回32 页1267 -> '第三十二一'
    另有 8 个回的首联锚点与权威起始页不一致（plan vs seq 分歧）。

本脚本给出每回的三类证据，供 decide_hui_fix.py 决策：
  A. 规范回号单元（直接可用）
  B. 残骸回号（含 '回' 字或数字模式的近邻单元，可规范化）
  C. 首联锚点（联句表匹配到的位置，含所在页与单元下标）
"""
import os, sys, json, re, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from zhconv import to_simplified

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
CN = "零一二三四五六七八九"

# 疑似回号残骸：含 '回'，或含中文数字且短
RE_LOOSE = re.compile(r"[第回]?[0-9一二三四五六七八九十百零两]{1,4}回?")


def jacc(a, b):
    if not a or not b:
        return 0.0
    sa, sb = set(a), set(b)
    return len(sa & sb) / float(len(sa | sb))


def main():
    base = json.load(open(os.path.join(BASE, "work", "book_base.json"),
                          encoding="utf-8"))
    seq = {int(x["hui"]): int(x["page"]) for x in
           json.load(open(os.path.join(BASE, "work", "hui_final_seq.json"),
                          encoding="utf-8"))}
    coup = {int(k): to_simplified(v) for k, v in
            json.load(open(os.path.join(BASE, "work", "bsf_couplets_merged.json"),
                           encoding="utf-8")).items()}
    pages = base["pages"]
    by_pno = {int(p["p"]): p for p in pages}

    # 逐页扫描联句匹配（只在 body 页，避免目录区干扰）
    # coup[v] 是 14 字（首联+次联），拆成首7/次7
    print("=" * 110)
    print("每回在底稿中的证据")
    print("=" * 110)
    for v in range(1, 34):
        cp = coup.get(v)
        sp = seq.get(v)
        if not cp:
            print("回%-3d  联句表无此回" % v)
            continue
        head, tail = cp[:7], cp[7:14]
        cands = []
        for pg in pages:
            if pg.get("kind") != "body":
                continue
            us = pg["u"]
            for i, u in enumerate(us):
                h = to_simplified("".join(HAN.findall(u)))
                if len(h) < 6:
                    continue
                s = jacc(h[:7], head)
                # 也看跨单元拼接（首联可能被拆两行）
                if i + 1 < len(us):
                    h2 = h + to_simplified("".join(HAN.findall(us[i + 1])))
                    s = max(s, jacc(h2[:14], cp[:14]) * 0.9)
                if s >= 0.55:
                    cands.append((s, int(pg["p"]), i))
        cands.sort(reverse=True)
        # 权威起始页优先
        pick = None
        for sc, p, i in cands:
            if p == sp:
                pick = (sc, p, i)
                break
        if pick is None and cands:
            pick = cands[0]

        # 该页的回号残骸
        debris = []
        if sp is not None and sp in by_pno:
            us = by_pno[sp]["u"]
            for i, u in enumerate(us):
                t = str(u)
                if "回" in t or (len(t) <= 5 and RE_LOOSE.fullmatch(t)):
                    debris.append((i, t))
        print("回%-3d 权威页=%-5s 首联匹配=%s" % (
            v, sp,
            "页%-5s ui%-4d sim=%.2f" % (pick[1], pick[2], pick[0]) if pick else "无"))
        print("        回号残骸: %s" % (debris[:6] if debris else "无"))
        if pick:
            pg = by_pno.get(pick[1])
            if pg:
                us = pg["u"]
                ctx = [str(x)[:16] for x in
                       us[max(0, pick[2] - 3):pick[2] + 3]]
                print("        首联邻域: %s" % ctx)


if __name__ == "__main__":
    main()
