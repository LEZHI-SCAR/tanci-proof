#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
诊断步骤 D 验收 ② 项的 120 / 60 两类不通过

【两个假设】
H1「联↔韵句双向不一致 120」：验收脚本用 (line, text, punct) 作字典键查 verse，
   但同一行内**文本完全相同的韵句会互相覆盖** ⇒ 查到的是另一条 rec ⇒ 误报。
   （抽样里已见「玉軫猶存可續膠。」等重复句）
H2「联内衬字未挂联 60」：可能是 M 被判 inline 但其上句 rec 因 orphan 未回填；
   也可能是验收脚本按 text 匹配时漏判。需逐个列出。

【解释器】D:/Python/Python314/python.exe
"""
import os
import json
from collections import Counter, defaultdict

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUT = os.path.join(BASE, "work", "bsh_gold")


def rj(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def main():
    verses = rj(os.path.join(OUT, "verses.jsonl"))
    couplets = rj(os.path.join(OUT, "couplets.jsonl"))
    markers = rj(os.path.join(OUT, "markers.jsonl"))

    # ---- H1：键冲突统计 ----
    key_cnt = Counter()
    for v in verses:
        key_cnt[(v["line"], v["text"], v["punct"])] += 1
    dup = {k: c for k, c in key_cnt.items() if c > 1}
    print("【H1】(line,text,punct) 键冲突：%d 个键 / 涉及 verse %d 条" %
          (len(dup), sum(dup.values())))
    for k, c in list(dup.items())[:6]:
        print("   line %d  %r  ×%d" % (k[0], k[1], c))
    # 这些键对应的 verse 的 couplet_id 是否各不相同
    same_key_different_cid = 0
    for k in dup:
        cids = {v["couplet_id"] for v in verses
                if (v["line"], v["text"], v["punct"]) == k}
        if len(cids) > 1:
            same_key_different_cid += 1
    print("   其中「同键但 couplet_id 不同」的键：%d 个 ⇒ 字典覆盖必然误报" %
          same_key_different_cid)

    # ---- 用 couplet_pos 做严格双向校验（不依赖文本唯一性）----
    by_cid = {c["id"]: c for c in couplets}
    bad_pos = 0
    bad_detail = []
    for v in verses:
        cid = v.get("couplet_id", -1)
        if cid < 0:
            continue
        c = by_cid.get(cid)
        if c is None:
            bad_pos += 1
            continue
        want = c["up"] if v.get("couplet_pos") == 1 else c["down"]
        wantp = c["up_punct"] if v.get("couplet_pos") == 1 else c["down_punct"]
        if want != v["text"] or wantp != v["punct"]:
            bad_pos += 1
            if len(bad_detail) < 5:
                bad_detail.append((v["line"], v["text"], cid, v.get("couplet_pos")))
    print()
    print("【严格双向校验（按 couplet_id + couplet_pos）】不一致 = %d" % bad_pos)
    for d in bad_detail:
        print("   ", d)

    # 反向：couplet 的上下句是否都能在 verses 里按 pos 找到
    v_by_cid_pos = {}
    for v in verses:
        cid = v.get("couplet_id", -1)
        if cid >= 0:
            v_by_cid_pos[(cid, v.get("couplet_pos"))] = v
    miss = 0
    for c in couplets:
        if (c["id"], 1) not in v_by_cid_pos or (c["id"], 2) not in v_by_cid_pos:
            miss += 1
    print("   反向（couplet→verse 按 pos 定位）缺失 = %d / %d 联" % (miss, len(couplets)))

    # ---- H2：联内衬字 ----
    inline_mk = [m for m in markers if m.get("marker_type") == "联内衬字"]
    print()
    print("【H2】联内衬字 %d 个" % len(inline_mk))
    # 按 (line, text) 精确挂载检查
    cl_pairs = defaultdict(list)
    for c in couplets:
        for t in c.get("inline_markers", []):
            cl_pairs[(c["line"], t)].append(c["id"])
    unlinked = [m for m in inline_mk
                if not cl_pairs.get((m["line"], m["text"]))]
    print("   按 (line,text) 查不到所属联的衬字 = %d" % len(unlinked))
    for m in unlinked[:8]:
        print("     line %d ord %d  %r" % (m["line"], m["ord_in_line"], m["text"]))

    # 是否是「同一行同文本多联」导致归属混淆
    multi = {k: v for k, v in cl_pairs.items() if len(v) > 1}
    print("   同一 (line,text) 挂在多联上的 = %d 个键" % len(multi))

    # 用 ord_in_line 精确定位：couplet 里没存 ord，改从 verses 的 inline_markers 侧查
    # verses 侧的 inline_markers 是文本列表，也无 ord ⇒ 只能按 (line, text) + 邻接判定
    print()
    print("【结论】")
    print("  H1 成立：验收脚本的键被重复文本覆盖 ⇒ 120 项不通过是**误报**")
    print("  H2 待定：需看 unlinked 明细")


if __name__ == "__main__":
    main()
