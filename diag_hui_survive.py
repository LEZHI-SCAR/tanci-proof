# -*- coding: utf-8 -*-
"""诊断：回目标题行在 hui_authority 后处理链中的存活情况。

不跑 BERT（标点用占位），只复现 build_book4.stage_punct 的后处理逻辑，
定位「135 个回号候选 -> 成品仅 18 个」的具体丢失环节。
"""
import os, re, sys, json, collections

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import hui_authority

BASE = os.path.join(HERE, "work", "book_base.json")
SEQ = os.path.join(HERE, "work", "hui_final_seq.json")

RE_HUI = hui_authority.RE_HUI
RE_HUI_IN = hui_authority.RE_HUI_IN


def cn2int(s):
    return hui_authority.cn_to_int(s)


def diagnose(seq_path=SEQ):
    d = json.load(open(BASE, encoding="utf-8"))
    pages = d["pages"]

    # 统计 1) 底稿候选
    cand = []
    for pg in pages:
        p = int(pg["p"])
        for i, u in enumerate(pg["u"]):
            s = str(u).strip()
            if re.match(r"^第.回$", s) or (re.match(r"^第.{1,4}回", s) and len(s) <= 6):
                cand.append((p, i, s))
    print("底稿回号候选: %d" % len(cand))

    # 统计 2) 版心剔除
    n_banxin = 0
    banxin_dropped = []
    page_units = []
    for pg in pages:
        units = [(str(u), "。") for u in pg["u"]]
        n = len(units)
        drop = hui_authority._banxin_tail_decide(units, n)
        page_units.append((int(pg["p"]), units, drop))
        for i in sorted(drop):
            t = units[i][0].strip()
            if re.match(r"^第.回$", t) or (re.match(r"^第.{1,4}回", t) and len(t) <= 6):
                n_banxin += 1
                banxin_dropped.append((int(pg["p"]), i, t))
    print("版心剔除吃掉 %d 个回号候选" % n_banxin)
    for b in banxin_dropped[:25]:
        print("   p%-5d ui%-4d %r" % b)

    # 统计 3) 目录页
    toc_pages = set()
    for pg in pages:
        units = page_units[[p for p, _, _ in []]] if False else None
    for pno, units, drop in page_units:
        n_hui = sum(1 for it in units
                    if RE_HUI.match(it[0].strip()))
        if n_hui >= 6:
            toc_pages.add(pno)
    print("目录页(>=6 个规范回号): %s" % sorted(toc_pages))
    n_toc = sum(1 for p, i, s in cand if p in toc_pages)
    print("目录页吃掉 %d 个候选" % n_toc)

    # 统计 4) target 为 None 的页
    hui_authority._hui_cache = None
    hui_authority._hui_starts = None
    hui_authority._hui_vals = None
    hui_authority._hui_cache = None
    hui_authority.load_map(seq_path)
    none_tgt = [c for c in cand if hui_authority.hui_of_page(c[0]) is None]
    print("无权威回号页(target=None) 的候选: %d" % len(none_tgt))

    # 统计 5) 全流程模拟
    out_pages = [(pno, list(units)) for pno, units, _ in page_units]
    out = hui_authority.process(out_pages, drop_shumei=True)
    surv = []
    for pno, units in out:
        for t, pu in units:
            if re.match(r"^第([0-9一二三四五六七八九十百零两]+)回$", t.strip()):
                v = cn2int(re.match(r"^第([0-9一二三四五六七八九十百零两]+)回$", t.strip()).group(1))
                surv.append((pno, v, t.strip()))
    print("最终存活独立回号行: %d" % len(surv))
    for s in surv:
        print("   p%-5d 第%s回" % (s[0], s[1]))
    vals = sorted(s[1] for s in surv)
    dup = [x for x, c in collections.Counter(vals).items() if c > 1]
    print("重复: %s" % dup)
    missing = [i for i in range(1, 33) if i not in vals]
    print("缺号: %s" % missing)
    return surv


if __name__ == "__main__":
    diagnose()
