#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
《笔生花》人工精校版 → 繁体韵句金标准（步骤 D）

════════════════════════════════════════════════════════════════════
【定位：这是「唯一人工真值」，不是质量尺子】
════════════════════════════════════════════════════════════════════
交接手册 §1 已明确：笔生花精校版是**工具链原型**的载体，
作为质量度量基准并不胜任（人工精校仅 5,504 字、全书 0.65%、独立版本源仅 1 个）。
它的价值在于：**文字内容已由用户人工核定**，
因此是**句级/韵句级精确率的唯一人工真值**（gold standard）。

本脚本的职责：把它从「一堆简体文本」变成「可评测的繁体韵句级金标准」。

════════════════════════════════════════════════════════════════════
【用户已确认的事实（交接手册 §9）】
════════════════════════════════════════════════════════════════════
  · 简繁混乱**源于人工输入时未转繁体**，**不是内容错误**；
  · 文字内容已人工核定 ⇒ s2t 后即可作真值。

【字形现状实测（2026-10-30，口径已修正）】
════════════════════════════════════════════════════════════════════
  源 docx 提取产物：work/docx/笔生花_精校本_第七回.txt
    61 非空行 / 5,504 汉字
  ⚠️ **不能用「t2s(c)==c ⇒ 是简体」** ——「一/不/人/是/了」等**简繁同形字**
     t2s 后仍等于自身，会被误判成简体（实测虚报 69.97% 简体）。
     正确口径是「s2t(c)!=c ⇒ 该字是简体字形残留 / 真简体字」。
     ⇒ 真简体字仅 **326 次（5.92%）**，其余 5,178 次（94.08%）是简繁同形字
       （含原本就是繁体的字，本法无法区分，也无需区分）。
  ⚠️ **既有繁体侧 s2t 不幂等字 = 0**（已是标准繁体，无需再转）
  ⚠️ **s2t 往返不保真字 = 0**（真简体字逐字 s2t 后 t2s 全部回到原字）
     ⇒ 本书**可以安全地做 s2t 统一字形**，不会引入错字。
  ⚠️ **一对多歧义面**（简体字有 ≥2 个繁体前身：发→發/髮、里→里/裏/裡…）
     全字表 140 个 / 3,549 个简体字 = 3.94%；
     本书命中 **68 次 / 26 种**（面 12、为 8、个 5、向 5、曲 4…）。
     其中转换后**选形待判**（与底本用字可能不一致）的仅 **10 次**
     （為 7 / 閑 2 / 眾 1）⇒ 逐条人工核对即可。

【结构实测：与步骤 C《再生缘》完全同构】
════════════════════════════════════════════════════════════════════
  7 字 431 句（韵句）/ 3 字 248 句（引首语）/ 其余散文
  标点分布：(7,，)232 (7,。)199 (7,；)17 (7,：)15 (3,，)248
  ⇒ 可**完全复用**步骤 C 的「下句锚定」联配对判据与引首语三角色模型。

【输出】work/bsh_gold/
    verses.jsonl    韵句级（7 字韵句 + 标点 + 联内位置 + 联界 + 引首语关联）
    couplets.jsonl  联级（每行一联）
    markers.jsonl   引首语（3 字）
    prose.jsonl     散文片段
    report.json     质检统计（含 s2t 歧义清单）
    正文-繁體.txt    繁体正文（人工校对底本）
    验收报告.txt     五项验收完整输出（由 verify_bsh_gold.py 生成）

【解释器】D:/Python/Python314/python.exe （纯标准库 + opencc）
"""

import config_paths as _cfg
import os
import re
import json
import argparse
from collections import Counter, defaultdict

BASE = _cfg.BASE
SRC = os.path.join(BASE, "work", "docx", "笔生花_精校本_第七回.txt")
OUT_DIR = os.path.join(BASE, "work", "bsh_gold")

try:
    import opencc
    CC = opencc.OpenCC("s2t")
except ImportError:
    CC = None

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
PUNS = "，。？！；：、…—"
PUN_CLASS = "[" + re.escape(PUNS) + "]"
PUN_ANY = re.compile(PUN_CLASS)
HALF2FULL = {".": "。", "?": "？", "!": "！", ",": "，", ";": "；", ":": "："}
WHITESPACE = " \t　"

COUPLET_END = set("。？！")     # 下句收尾（联末）
COUPLET_MID = set("，；")       # 上句收尾（联内）
MARKER_MAX_LEN = 4
VERSE_LEN = 7
TITLE_MAX = 10

TITLE_RE = re.compile(r"^\s*第([一二三四五六七八九十百零]+)\s*回[\s　]*(.*)$")
NOISE_RE = re.compile(r"^[\s\-=—_.*·．。]{4,}$")


def s2t(s):
    return CC.convert(s) if CC else s


def is_ascii_alnum(ch):
    """⚠️ str.isalnum() 对汉字也返回 True，必须显式 is_ascii()。"""
    return ch.isascii() and ch.isalnum()


def normalize_punct(s):
    out = []
    for i, ch in enumerate(s):
        if ch in HALF2FULL:
            prev = s[i - 1] if i > 0 else ""
            nxt = s[i + 1] if i + 1 < len(s) else ""
            out.append(ch if (is_ascii_alnum(prev) and is_ascii_alnum(nxt))
                       else HALF2FULL[ch])
        else:
            out.append(ch)
    return "".join(out)


def split_sentences(line):
    res = []
    for seg in re.split(r"(?<=" + PUN_CLASS + r")", line):
        seg = seg.strip()
        if not seg:
            continue
        m = re.search(PUN_CLASS + r"$", seg)
        tail = m.group(0) if m else ""
        core = (seg[: m.start()] if m else seg).strip()
        if core:
            res.append((core, tail))
    return res


def n_han_of(s):
    return len(HAN.findall(s))


def is_title_line(sents, raw_line):
    if NOISE_RE.match(raw_line):
        return False
    if TITLE_RE.match(raw_line):
        return True
    bare = re.sub(r"[" + WHITESPACE + r"]+", "", raw_line)
    if not bare or PUN_ANY.search(bare):
        return False
    lens = [n_han_of(c) for c, _ in sents]
    return bool(lens) and max(lens) <= TITLE_MAX


def build(out_dir, src=SRC):
    raw = open(src, encoding="utf-8", errors="ignore").read()
    raw = normalize_punct(raw)

    st = Counter()
    st["marker_text_dist"] = Counter()
    st["marker_type_dist"] = Counter()
    st["verse_slot_dist"] = Counter()
    st["tail_punct_dist"] = Counter()
    st["couplet_shape"] = Counter()
    st["couplet_form"] = Counter()

    verses, couplets, markers, prose = [], [], [], []
    pending_up = []
    # ⚠️⚠️ **键必须是 (行号, 行内下标)，不能用裸下标**（2026-10-30 修正）
    #   idx 是**行内** items 下标，每行都从 0 重新计数。
    #   若用裸 idx 作键且此 dict 跨行累积 ⇒ 后一行同下标的「下句」会**覆盖**
    #   前一行的记录 ⇒ 回填时取到**别的行**的下句 ⇒ 联整体张冠李戴。
    #   实测后果：171 联中 120 联跨行错配。
    pending_dn = {}
    row_verse_dist = defaultdict(int)
    cur_hui = 0

    lines = raw.split("\n")
    for ln, raw_line in enumerate(lines, 1):
        if not raw_line.strip():
            continue
        s = raw_line.strip()
        st["han_total"] += n_han_of(s)
        sents = split_sentences(s)

        # ---- 回目行 ----
        if is_title_line(sents, s):
            mh = TITLE_RE.match(s)
            if mh:
                cur_hui += 1
                st["hui_total"] = cur_hui
                title_text = "第%s回" % mh.group(1)
                title_name = mh.group(2).strip()
                mtype = "回目"
            else:
                title_text = " ".join(c for c, _ in sents)
                title_name = ""
                mtype = "回目"
            markers.append({
                "file": os.path.basename(src), "line": ln,
                "text": title_text, "title_name": title_name, "punct": "",
                "nchar": n_han_of(title_text + title_name),
                "n_slot": n_han_of(title_text + title_name),
                "marker_type": mtype, "ord_in_line": 0,
                "role": "title", "hui": cur_hui,
            })
            st["title_total"] += 1
            continue

        # ---- 切分为项 ----
        items = []
        for core, tail in sents:
            n_h = n_han_of(core)
            if n_h == VERSE_LEN:
                items.append(("V", core, tail))
            elif 0 < n_h <= MARKER_MAX_LEN and tail in ("，", "；"):
                items.append(("M", core, tail))
            elif 0 < n_h <= MARKER_MAX_LEN and tail == "：":
                items.append(("T", core, tail))
            else:
                items.append(("P", core, tail))

        # ---- 散文段抽取 ----
        prose_run = []
        prose_start = 0

        def _flush_prose():
            nonlocal prose_run, prose_start
            if not prose_run:
                return
            txt = "".join(x[1] + x[2] for x in prose_run)
            prose.append({
                "file": os.path.basename(src), "line": ln,
                "text": txt, "nchar": n_han_of(txt),
                "ord_in_line": prose_start, "role": "prose",
            })
            st["prose_fragments"] += 1
            prose_run = []

        for i_it, it in enumerate(items):
            if it[0] in ("P", "T"):
                if not prose_run:
                    prose_start = i_it
                prose_run.append(it)
            else:
                _flush_prose()
        _flush_prose()

        # ---- 韵文段：下句锚定配对 ----
        runs = []
        cur = []
        for idx, it in enumerate(items):
            if it[0] in ("P", "T"):
                if cur:
                    runs.append(cur)
                    cur = []
                continue
            cur.append((idx, it))
        if cur:
            runs.append(cur)

        row_verse_n = 0
        for run in runs:
            used_up = set()
            role = {}
            pair_of = {}
            for pos in range(len(run)):
                idx, (k, t, tl) = run[pos]
                if k != "V" or tl not in COUPLET_END:
                    continue
                j = pos - 1
                while j >= 0 and run[j][1][0] == "M":
                    j -= 1
                if j < 0:
                    st["orphan_down"] += 1
                    continue
                if run[j][1][0] != "V" or run[j][1][2] not in COUPLET_MID:
                    st["orphan_down"] += 1
                    continue
                if run[j][0] in used_up:
                    st["orphan_down"] += 1
                    continue
                used_up.add(run[j][0])
                lead = []
                a = j - 1
                while a >= 0 and run[a][1][0] == "M":
                    lead.append(run[a][0])
                    a -= 1
                inner = []
                b = j + 1
                while b < pos and run[b][1][0] == "M":
                    inner.append(run[b][0])
                    b += 1
                pair_of[run[j][0]] = (idx, lead, inner)
                role[run[j][0]] = "up"
                role[idx] = "down"
                # ⚠️ **两种引首语角色必须分开记**（2026-10-30 修正）：
                #   lead  = 上句**之前**的引首语（占上句位）
                #   inner = 上句与下句**之间**的引首语（联内衬字）
                #   此前两者都记成 role="inline" ⇒ marker_type 全部标成「联内衬字」，
                #   而 couplet 里两者分列 lead_markers / inline_markers
                #   ⇒ 验收按 inline_markers 反查时，上句位引首语全部「查无所属」。
                for m in lead:
                    role[m] = "lead"
                for m in inner:
                    role[m] = "inline"
                st["couplet_total"] += 1
                st["couplet_shape"]["%d×%d" % (n_han_of(run[j][1][1]),
                                                n_han_of(t))] += 1
                if lead:
                    st["couplet_form"]["上句位引首语%d个" % len(lead)] += 1
                if inner:
                    st["couplet_form"]["联内引首语%d个" % len(inner)] += 1

            for pos, (idx, (k, t, tl)) in enumerate(run):
                r = role.get(idx)
                if k == "V":
                    rec = {
                        "file": os.path.basename(src), "line": ln,
                        "text": t, "punct": tl,
                        "nchar": len(t), "n_slot": len(t),
                        "gaps": [], "role": "verse", "anomaly": False,
                        "ord_in_line": idx,
                        "cells": list(t),
                        "hui": cur_hui,
                        "couplet_id": -1, "couplet_pos": 0,
                        "couplet_end": False,
                        "lead_markers": [], "inline_markers": [],
                    }
                    row_verse_n += 1
                    st["verse_total"] += 1
                    st["verse_slot_dist"][rec["n_slot"]] += 1
                    st["tail_punct_dist"][tl] += 1
                    if r == "up":
                        dn_idx, lead, inner = pair_of[idx]
                        rec["couplet_pos"] = 1
                        pending_up.append((rec, idx, dn_idx, lead, inner))
                    elif r == "down":
                        rec["couplet_pos"] = 2
                        rec["couplet_end"] = True
                        pending_dn[(ln, idx)] = rec
                    else:
                        rec["orphan"] = True
                        st["orphan_verse"] += 1
                    verses.append(rec)
                else:
                    if r == "inline":
                        mtype = "联内衬字"
                    elif r == "lead":
                        mtype = "上句位引首语"
                    elif tl == "：":
                        mtype = "提示语"
                    else:
                        mtype = "引首语"
                    markers.append({
                        "file": os.path.basename(src), "line": ln,
                        "text": t, "punct": tl,
                        "nchar": len(t), "n_slot": len(t),
                        "marker_type": mtype, "ord_in_line": idx,
                        "role": "marker", "hui": cur_hui,
                    })
                    st["marker_total"] += 1
                    st["marker_text_dist"][t] += 1
                    st["marker_type_dist"][mtype] += 1
        if row_verse_n:
            row_verse_dist[row_verse_n] += 1

    # ---------- 回填联级 ----------
    mk_index = {}
    for m in markers:
        mk_index[(m["line"], m["ord_in_line"])] = m
    for rec, up_idx, dn_idx, lead, inner in pending_up:
        # ⚠️ 键含行号 ⇒ 取到的下句必定与上句**同源行**（此前用裸下标会取到别行的下句）
        dn = pending_dn.get((rec["line"], dn_idx))
        if dn is None:
            rec["couplet_orphan"] = True
            continue
        cid = len(couplets)
        rec["couplet_id"] = cid
        dn["couplet_id"] = cid
        rec["lead_markers"] = [mk_index[(rec["line"], m)]["text"]
                               for m in lead if (rec["line"], m) in mk_index]
        rec["inline_markers"] = [mk_index[(rec["line"], m)]["text"]
                                 for m in inner if (rec["line"], m) in mk_index]
        dn["inline_markers"] = rec["inline_markers"]
        couplets.append({
            "id": cid, "file": os.path.basename(src), "line": rec["line"],
            "up": rec["text"], "down": dn["text"],
            "up_punct": rec["punct"], "down_punct": dn["punct"],
            "lead_markers": rec["lead_markers"],
            "inline_markers": rec["inline_markers"],
            "form": "tanci", "hui": rec["hui"],
        })

    # ---------- 落盘 ----------
    os.makedirs(out_dir, exist_ok=True)
    for key, recs in (("verses", verses), ("couplets", couplets),
                      ("markers", markers), ("prose", prose)):
        with open(os.path.join(out_dir, key + ".jsonl"), "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---------- s2t 歧义清单 ----------
    # ⚠️⚠️ **口径修正（2026-10-30，重要）**
    #
    # 旧写法（步骤 C 曾用）：
    #     ambset = { ch : t2s(s2t(ch)) != ch }     # 全字表 3,562 个
    # 这个集合里**简体字 0 个、全是繁体字**（繁体字 s2t 不变、t2s 会变 ⇒ 落选）。
    # 它测的是「繁体字在 t2s 下不可逆」，与「s2t 一对多歧义」**不是同一件事**，
    # 却曾被标为「s2t 歧义字」并据此得出「歧义面 0.00399%」的结论 ⇒ **该结论作废**。
    #
    # 正确口径（一对多歧义）：对简体字 c，设 T(c) = { t : t2s(t) = c }（繁体前身集）。
    #   |T(c)| ≥ 2 ⇒ c 的繁体写法不唯一（发→{發,髮}、里→{里,裏,裡}…）⇒ 真歧义。
    #
    # 再分两层：
    #   ① 歧义面 = 源文真简体字 ∩ 一对多歧义集 ⇒ 「需要选字形」的字数
    #   ② 选形待判 = 转换后落在 T(c)\{s2t 默认解} 的字 ⇒ 「与底本用字可能不一致」的字数
    #   ③ 往返保真 = t2s(s2t(c)) != c ⇒ **转换本身引入错字**（最严重）
    # 实测本书：① 68 次 / 26 种；② 10 次；③ 0 个 ⇒ s2t 对本书无损。
    if CC:
        cs = opencc.OpenCC("t2s")
        pre = defaultdict(set)
        for cp in range(0x4E00, 0x9FA6):
            t = chr(cp)
            c = cs.convert(t)
            if c != t:
                pre[c].add(t)
        ambset = {c: ts for c, ts in pre.items() if len(ts) >= 2}

        src_han = [c for c in raw if HAN.match(c)]
        true_simp = [c for c in src_han if s2t(c) != c]
        st["han_true_simplified"] = len(true_simp)
        st["han_same_shape"] = len(src_han) - len(true_simp)

        amb_hit = Counter()
        for c in true_simp:
            if c in ambset:
                amb_hit[c] += 1
        st["s2t_ambiguous"] = amb_hit
        st["s2t_ambiguous_chars"] = len(amb_hit)
        st["s2t_ambiguous_total"] = sum(amb_hit.values())

        # 往返保真：转换后能否回到原简体字（=0 才是无损）
        rt_bad = sorted({c for c in true_simp if cs.convert(s2t(c)) != c})
        st["s2t_roundtrip_fail_chars"] = len(rt_bad)
        st["s2t_roundtrip_fail_list"] = "".join(rt_bad)

        # 选形待判：转换结果 ≠ 唯一解时，需与底本用字核对
        risky = set()
        for c, ts in ambset.items():
            keep = s2t(c)
            risky |= (ts - {keep})
        pending = Counter()
        for v in verses:
            for ch in v["text"]:
                if ch in risky:
                    pending[ch] += 1
        st["s2t_pending_shape"] = pending
        st["s2t_pending_shape_chars"] = len(pending)
        st["s2t_pending_shape_total"] = sum(pending.values())

    v7 = st["verse_slot_dist"][7]
    rep = {
        "source": src,
        "files_total": 1,
        "han_total": st["han_total"],
        "hui_total": st["hui_total"],
        "verse_total": st["verse_total"],
        "verse_slot7_total": v7,
        "verse_slot7_ratio": round(v7 / max(1, st["verse_total"]), 6),
        "verse_slot_dist": dict(st["verse_slot_dist"]),
        "tail_punct_dist": dict(st["tail_punct_dist"]),
        "marker_total": st["marker_total"],
        "marker_type_dist": dict(st["marker_type_dist"]),
        "marker_text_dist": dict(st["marker_text_dist"].most_common(60)),
        "title_total": st["title_total"],
        "couplet_total": st["couplet_total"],
        "couplet_shape": dict(st["couplet_shape"]),
        "couplet_form": dict(st["couplet_form"]),
        "orphan_down": st["orphan_down"],
        "orphan_verse": st["orphan_verse"],
        "prose_fragments": len(prose),
        "row_verse_cnt": dict(sorted(row_verse_dist.items())),
        "s2t_ambiguous": dict(st["s2t_ambiguous"].most_common(50)),
        "s2t_ambiguous_chars": st["s2t_ambiguous_chars"],
        "s2t_ambiguous_total": st["s2t_ambiguous_total"],
        "s2t_roundtrip_fail_chars": st["s2t_roundtrip_fail_chars"],
        "s2t_roundtrip_fail_list": st["s2t_roundtrip_fail_list"],
        "s2t_pending_shape": dict(st["s2t_pending_shape"].most_common(50)),
        "s2t_pending_shape_chars": st["s2t_pending_shape_chars"],
        "s2t_pending_shape_total": st["s2t_pending_shape_total"],
        "han_true_simplified": st["han_true_simplified"],
        "han_same_shape": st["han_same_shape"],
    }
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)

    with open(os.path.join(out_dir, "正文-繁體.txt"), "w", encoding="utf-8") as f:
        f.write(s2t(raw))

    print("=" * 78)
    print("《笔生花》繁体金标准构建完成")
    print("=" * 78)
    print("输出目录: %s" % out_dir)
    print()
    print("汉字总数      %d" % st["han_total"])
    print("回目          %d" % st["hui_total"])
    print("韵句          %d（7字段 %d = %.2f%%）" %
          (st["verse_total"], v7, 100.0 * v7 / max(1, st["verse_total"])))
    print("联            %d  联形 %s" % (st["couplet_total"],
                                          dict(st["couplet_shape"].most_common(4))))
    print("引首语/marker %d  类型 %s" % (st["marker_total"],
                                          dict(st["marker_type_dist"])))
    print("散文片段      %d" % len(prose))
    print("孤立下句 %d / 孤立韵句 %d" % (st["orphan_down"], st["orphan_verse"]))
    print("字形         真简体 %d（%.2f%%）/ 简繁同形 %d（%.2f%%）" %
          (st["han_true_simplified"], 100.0 * st["han_true_simplified"] / max(1, st["han_total"]),
           st["han_same_shape"], 100.0 * st["han_same_shape"] / max(1, st["han_total"])))
    print("s2t 歧义面   %d 次 / %d 种（真简体∩一对多）" %
          (st["s2t_ambiguous_total"], st["s2t_ambiguous_chars"]))
    print("  往返不保真 %d 个  ⇒ %s" %
          (st["s2t_roundtrip_fail_chars"],
           "s2t 无损 ✓" if st["s2t_roundtrip_fail_chars"] == 0 else "存在错字风险 ✗"))
    print("  选形待判   %d 次 / %d 种（与底本用字可能不一致）" %
          (st["s2t_pending_shape_total"], st["s2t_pending_shape_chars"]))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--src", default=SRC)
    a = ap.parse_args()
    build(a.out, a.src)


if __name__ == "__main__":
    main()
