#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
榴花梦晋江版标签集 · 验收脚本（步骤 A）

五项验收：
  ① 全量回溯：标签集能否**无损还原**原文每一行的汉字序列
  ② 首卷前 10 行逐行核对（人工可读）
  ③ 随机抽样 20 条（原文 → 拆解结果）
  ④ 联配对抽检（标准行 / 套曲行 / 词行 / 跨行联）
  ⑤ 结构统计（格位、标点、联形态）

用法：D:/Python/Python314/python.exe verify_lhm_jj_verses.py [--out work/lhm_jj_verses]
"""

import config_paths as _cfg
import os
import re
import json
import glob
import random
import argparse
from collections import Counter, defaultdict

SRC_DIR = os.path.join(_cfg.NEWBOOK, r"榴花梦晋江版")
OUT_DIR = os.path.join(_cfg.BASE, r"work/lhm_jj_verses")

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
PUNS = "，。？！；：、…—"
PUN_CLASS = "[" + re.escape(PUNS) + "]"
WHITESPACE = " \t　"
HALF2FULL = {".": "。", "?": "？", "!": "！", ",": "，", ";": "；", ":": "："}
PROSE_FILES = {
    "001_《榴花梦》序.txt",
    "002_榴花梦自序以及题词.txt",
    "目录.txt",
}


def normalize_punct(s):
    out = []
    for i, ch in enumerate(s):
        if ch in HALF2FULL:
            prev = s[i - 1] if i > 0 else ""
            nxt = s[i + 1] if i + 1 < len(s) else ""
            if prev.isascii() and prev.isalnum() and nxt.isascii() and nxt.isalnum():
                out.append(ch)
            else:
                out.append(HALF2FULL[ch])
        else:
            out.append(ch)
    return "".join(out)


def main(out_dir):
    V = [json.loads(l) for l in open(os.path.join(out_dir, "verses.jsonl"), encoding="utf-8")]
    C = [json.loads(l) for l in open(os.path.join(out_dir, "couplets.jsonl"), encoding="utf-8")]
    M = [json.loads(l) for l in open(os.path.join(out_dir, "markers.jsonl"), encoding="utf-8")]
    P = [json.loads(l) for l in open(os.path.join(out_dir, "prose.jsonl"), encoding="utf-8")]
    rep = json.load(open(os.path.join(out_dir, "report.json"), encoding="utf-8"))

    byline = defaultdict(list)
    for v in V:
        byline[(v["file"], v["line"])].append(v)
    mline = defaultdict(list)
    for m in M:
        mline[(m["file"], m["line"])].append(m)

    # ══════════ ① 全量回溯校验 ══════════
    print("=" * 78)
    print("① 全量回溯校验 —— 标签集能否无损还原原文每一行的汉字序列")
    print("=" * 78)
    files = sorted(f for f in glob.glob(os.path.join(SRC_DIR, "*.txt"))
                   if "全文" not in os.path.basename(f))
    tot = ok = miss = 0
    misssamp = []
    for f in files:
        base = os.path.basename(f)
        if base in PROSE_FILES:
            continue
        for ln, line in enumerate(open(f, encoding="utf-8").read().split("\n"), 1):
            s = normalize_punct(line.strip().lstrip("\ufeff"))
            if not s:
                continue
            exp = "".join(HAN.findall(s))
            if not exp:
                continue
            vs = byline.get((base, ln), [])
            ms = mline.get((base, ln), [])
            if not vs and not ms:
                miss += 1
                if len(misssamp) < 8:
                    misssamp.append((base, ln, exp[:60], "(无任何记录)"))
                continue
            tot += 1
            # 按行内出现顺序拼接（marker 与 verse 交织）
            recs = [(v["ord_in_line"], v["text"]) for v in vs]
            recs += [(m["ord_in_line"], m["text"]) for m in ms]
            recs.sort(key=lambda x: x[0])
            got = "".join(t.replace(" ", "") for _, t in recs)
            if got == exp:
                ok += 1
            else:
                miss += 1
                if len(misssamp) < 8:
                    misssamp.append((base, ln, exp[:60], got[:60]))
    print("  受检正文行 %d" % tot)
    print("  完全还原 %d   失配 %d   还原率 %.4f%%" % (ok, miss, 100 * ok / max(1, tot)))
    for b, l, e, g in misssamp:
        print("    失配 %s L%d\n      期望: %s\n      实得: %s" % (b, l, e, g))

    # ══════════ ② 首卷前 10 行逐行核对 ══════════
    print()
    print("=" * 78)
    print("② 首卷 003_第一卷.txt 前 10 行逐行核对")
    print("=" * 78)
    raw = open(os.path.join(SRC_DIR, "003_第一卷.txt"), encoding="utf-8").read().split("\n")
    for ln in range(1, 11):
        orig = raw[ln - 1].strip().lstrip("\ufeff")
        if not orig:
            continue
        vs = byline.get(("003_第一卷.txt", ln), [])
        ms = mline.get(("003_第一卷.txt", ln), [])
        parts = []
        for v in vs:
            cell = "".join(v["cells"])
            parts.append("%s%s[%s%s]" % (v["text"], v["punct"] or "·",
                                        "联%d" % v["couplet_pos"],
                                        "末" if v["couplet_end"] else ""))
        for m in ms:
            parts.append("〈%s〉%s" % (m["text"], m["punct"] or "·"))
        print("  L%-3d %s" % (ln, orig))
        print("       → " + ("  ".join(parts) if parts else "(空)"))

    # ══════════ ③ 随机抽样 20 条 ══════════
    print()
    print("=" * 78)
    print("③ 随机抽样 20 条（原文行 → 拆解）")
    print("=" * 78)
    random.seed(20260908)
    for v in random.sample(V, 20):
        src = open(os.path.join(SRC_DIR, v["file"]), encoding="utf-8").read().split("\n")
        print("  %s L%d" % (v["file"], v["line"]))
        print("    原文: %s" % src[v["line"] - 1].strip()[:88])
        print("    韵句: %s%s  格位=%s  联位=%d%s%s" % (
            v["text"], v["punct"] or "·",
            "".join(v["cells"]), v["couplet_pos"],
            "·联末" if v["couplet_end"] else "",
            "  [缺字%s]" % ",".join(str(g["slot"]) + ":" + g["ch"] for g in v["gaps"])
            if v["gaps"] else ""))

    # ══════════ ④ 联配对抽检 ══════════
    print()
    print("=" * 78)
    print("④ 联配对抽检")
    print("=" * 78)
    print("-- 4.1 标准正文行（4 句 = 2 联）--")
    for c in C:
        if c["file"] == "003_第一卷.txt" and c["line"] in (4, 5):
            print("   L%-4d 「%s」%s  ‖  「%s」%s   [%s+%s] %s" % (
                c["line"], c["up"], c["up_punct"], c["down"], c["down_punct"],
                c["up_kind"], c["down_kind"], c["form"]))
    print("-- 4.2 套曲行（曲牌占联1上句位）--")
    for c in C:
        if c["file"] == "021_第十九卷.txt" and c["line"] in (141, 143):
            print("   L%-4d 「%s」%s  ‖  「%s」%s   [%s+%s] %s" % (
                c["line"], c["up"], c["up_punct"], c["down"], c["down_punct"],
                c["up_kind"], c["down_kind"], c["form"]))
    print("-- 4.3 词行（《丑奴儿令》7-4-4-7，叠句非半联）--")
    for c in C:
        if c["file"] == "006_第四卷.txt" and c["line"] in (140, 143):
            print("   L%-4d 「%s」%s  ‖  「%s」%s   [%s+%s] %s" % (
                c["line"], c["up"], c["up_punct"], c["down"], c["down_punct"],
                c["up_kind"], c["down_kind"], c["form"]))
    print("-- 4.4 提示语不占位（「句云：」）--")
    for c in C:
        if c["file"] == "004_第二卷.txt" and c["line"] in (161,):
            print("   L%-4d 「%s」%s  ‖  「%s」%s   [%s+%s] %s" % (
                c["line"], c["up"], c["up_punct"], c["down"], c["down_punct"],
                c["up_kind"], c["down_kind"], c["form"]))
    print("-- 4.5 跨行联 %d 条，随机 6 --" % sum(1 for c in C if c["cross_line"]))
    cross = [c for c in C if c["cross_line"]]
    for c in random.sample(cross, min(6, len(cross))):
        print("   %s L%d→L%d  「%s」%s  ‖  「%s」%s" % (
            c["file"], c["line"], c["line_down"], c["up"], c["up_punct"],
            c["down"], c["down_punct"]))

    # ══════════ ⑤ 结构统计 ══════════
    print()
    print("=" * 78)
    print("⑤ 结构统计")
    print("=" * 78)
    print("  韵句 %d，其中 7 格句 %d（%.3f%%）" % (
        rep["verse_total"], rep["verse_slot7_total"], rep["verse_slot7_ratio"] * 100))
    print("  格位分布:", rep["verse_slot_dist"])
    print("  含缺字韵句 %d，缺字字符 %d 个：%s" % (
        rep["gap_verse_total"], rep["gap_char_total"], rep["gap_char_dist"]))
    print("  曲牌/套数/引首标记 %d（不同文本 %d 种）" % (
        rep["marker_total"], len(rep["marker_text_dist"])))
    print("  回目片段 %d（回目行 %d）" % (rep["title_total"], rep["title_lines"]))
    print("  句末标点:", rep["tail_punct_dist"])
    print("  联总数 %d（跨行联 %d，孤立联尾 %d）" % (
        rep["couplet_total"], rep["cross_line_couplet"], rep["orphan_tail"]))
    print("  联形态:", rep["couplet_shape"])
    print("  联体分类:", Counter(c["form"] for c in C).most_common())
    print("  标点-格律一致:", rep["punct_conform"])
    pc = rep["punct_conform"]
    tot_c = sum(pc.values())
    good = pc.get("联末-标点为联末符", 0) + pc.get("联内-标点为逗号", 0)
    print("  → 一致率 %.2f%%" % (100 * good / max(1, tot_c)))
    print("  散文片段 %d" % rep["prose_fragments"])
    print("  行内韵句数分布 TOP8:", rep["row_verse_cnt"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DIR)
    a = ap.parse_args()
    main(a.out)
