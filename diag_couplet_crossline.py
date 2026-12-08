#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
诊断：pending_dn 键碰撞导致的联记录错配（两书同源缺陷）

════════════════════════════════════════════════════════════════════
【根因】
════════════════════════════════════════════════════════════════════
build_zy_trad_verses.py / build_bsh_gold.py 的回填阶段：

    pending_up = []          # 定义在**行循环之外**（跨行累积）
    pending_dn = {}          # 定义在**行循环之外**（跨行累积）
    ...
    for run in runs:
        ...
        pending_up.append((rec, idx, dn_idx, lead, inner))   # idx = 行内下标
        pending_dn[idx] = rec                                # ⚠️ idx = **行内**下标

`idx` 是**行内 items 下标**，每行都从 0 重新计数 ⇒ `pending_dn` 的键**跨行碰撞**：
后一行出现同下标的"下句"时，会**覆盖**前一行的记录。

后果：
  ① `pending_dn.get(dn_idx)` 取到的可能是**别的行**的下句 ⇒
     couplets.jsonl 里该联的 down 文本 / line **张冠李戴**；
  ② `dn["couplet_id"] = cid` 把**他行的 verse** 挂到本联 ⇒
     verses.jsonl 里那个 verse 的 couplet_id 被改写；
  ③ lead/inline markers 靠 `mk_index[(rec["line"], m)]` 查，
     但 couplet 的 line 取自 rec（对），marker 文本却被挂到错的联上。

    注意：`role` / `pair_of` / `used_up` 都在 `for run in runs:` 内部新建 ⇒
    **行内配对本身是正确的**，错的只有**跨行回填**阶段。

【诊断口径（独立于构建器）】
════════════════════════════════════════════════════════════════════
对每个联 c：
  · 从 verses 反查 couplet_id == c.id 的记录，必须**恰有 2 条**；
  · 这 2 条的 line 必须**都等于 c["line"]**；
  · 这 2 条的 text/punct 必须分别等于 c["up"]/c["up_punct"]、c["down"]/c["down_punct"]；
  · 它们的 couplet_pos 必须分别是 1 和 2。

【解释器】D:/Python/Python314/python.exe
"""
import os
import json
from collections import Counter, defaultdict

BASE = r"D:\Program Files\WorkBuddy\bshtmp"


def rj(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def check(tag, out_dir):
    verses = rj(os.path.join(out_dir, "verses.jsonl"))
    couplets = rj(os.path.join(out_dir, "couplets.jsonl"))
    markers = rj(os.path.join(out_dir, "markers.jsonl"))

    by_cid = defaultdict(list)
    for v in verses:
        cid = v.get("couplet_id", -1)
        if cid >= 0:
            by_cid[cid].append(v)

    n_pair_missing = 0      # 该联在 verses 里不足 2 条
    n_cross_line = 0        # 联内 verse 跨行
    n_text_mismatch = 0     # 联文本与 verse 对不上
    n_couplet_line_wrong = 0  # verse.line != couplet.line
    n_pos_wrong = 0
    n_mark_misplaced = 0    # 联内衬字/引首语挂错联

    # 衬字挂载检查：按 (line, text) 反查
    mk_pos = {}
    for m in markers:
        if m.get("role") == "marker":
            mk_pos[(m["line"], m["ord_in_line"])] = m
    cl_marker_keys = set()
    for c in couplets:
        for t in c.get("lead_markers", []):
            cl_marker_keys.add((c["line"], t))
        for t in c.get("inline_markers", []):
            cl_marker_keys.add((c["line"], t))

    for c in couplets:
        vs = by_cid.get(c["id"], [])
        if len(vs) != 2:
            n_pair_missing += 1
            continue
        if any(v["line"] != c["line"] for v in vs):
            n_cross_line += 1
        up = [v for v in vs if v.get("couplet_pos") == 1]
        dn = [v for v in vs if v.get("couplet_pos") == 2]
        if len(up) != 1 or len(dn) != 1:
            n_pos_wrong += 1
            continue
        if up[0]["text"] != c["up"] or up[0]["punct"] != c["up_punct"]:
            n_text_mismatch += 1
        if dn[0]["text"] != c["down"] or dn[0]["punct"] != c["down_punct"]:
            n_text_mismatch += 1
        if up[0]["line"] != c["line"] or dn[0]["line"] != c["line"]:
            n_couplet_line_wrong += 1

    # 引首语/衬字归属：联内衬字必须出现在某个联里
    for m in markers:
        if m.get("marker_type") == "联内衬字":
            if (m["line"], m["text"]) not in cl_marker_keys:
                n_mark_misplaced += 1

    print("=" * 74)
    print(tag)
    print("=" * 74)
    print("  联总数 %d" % len(couplets))
    print("  ① 该联在 verses 里凑不齐 2 条     : %d" % n_pair_missing)
    print("  ② 联内 verse 跨行                  : %d" % n_cross_line)
    print("  ③ couplet 文本 ≠ verse 文本        : %d" % n_text_mismatch)
    print("  ④ verse.line ≠ couplet.line        : %d" % n_couplet_line_wrong)
    print("  ⑤ couplet_pos 异常                 : %d" % n_pos_wrong)
    print("  ⑥ 联内衬字未挂到任何联              : %d" % n_mark_misplaced)
    bad = (n_pair_missing + n_cross_line + n_text_mismatch +
           n_couplet_line_wrong + n_pos_wrong + n_mark_misplaced)
    print("  ⇒ %s" % ("结构完全自洽 ✓" if bad == 0 else "存在错配 ✗（%d 处）" % bad))

    # 打印前 5 个错配样例
    shown = 0
    for c in couplets:
        vs = by_cid.get(c["id"], [])
        if len(vs) != 2:
            continue
        if any(v["line"] != c["line"] for v in vs) or \
           any(v["text"] != (c["up"] if v.get("couplet_pos") == 1 else c["down"])
               for v in vs):
            if shown < 5:
                print("    ✗ 联 id=%d 声明 line=%d：up=%r dn=%r" %
                      (c["id"], c["line"], c["up"], c["down"]))
                for v in vs:
                    print("        verse line=%d pos=%d text=%r cid=%d" %
                          (v["line"], v.get("couplet_pos"), v["text"], v.get("couplet_id")))
                shown += 1
    print()


def main():
    check("《再生缘》（步骤 C 已交付产物）", os.path.join(BASE, "work", "zy_trad_verses"))
    check("《笔生花》（步骤 D 本轮产物）", os.path.join(BASE, "work", "bsh_gold"))


if __name__ == "__main__":
    main()
