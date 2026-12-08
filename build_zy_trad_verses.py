#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
《再生缘》陈端生本 → 弹词韵句标签集构建器（步骤 C）

════════════════════════════════════════════════════════════════════
【为什么是这一步、为什么走 s2t 路线】
════════════════════════════════════════════════════════════════════
《再生缘》有三个源：
  A 再生缘-陈端生.txt    65 万字，**简体**，**人工精校标点**，句级混排仅 0.03%
  B NLC892 抄本 OCR      20 册，44.6 万字，繁体，影印 OCR
  C CADAL 全傳 OCR       40 册，103 万字，繁体，影印 OCR

交接手册 §6 步骤 C 原写「优先与影印本对齐迁标（保真），退路才是 s2t」。
**本轮实测把这条路否决了**（probe_zy_ceiling.py / probe_zy_same.py）：

  · B ↔ A 的字符多重集交集 0.9391（文本高度同源）
  · 但 **字符级对齐上限只有 0.62**（B）/ 0.68（C）
    —— A 的随机 40~60 字片段在 B 中的最佳一致率中位仅 0.6167
  · **A 的 12 字片段在 B 中能定位到 >=10 字连续对应的：1/10**；在 C 中：**0/10**
  · K-gram 命中率：K=6 时 B 仅 **2.39%**、C 仅 **2.79%**

根因（probe_zy_scramble2/3.py 已定位）：B/C 的影印 OCR 是**竖排小字双行夹注**，
一行文本是**两列交错**的碎片，行序本身也乱 ⇒ 逐字标点迁移在数据层不成立。

⇒ **只能走 s2t 路线**。而这条路在本书是安全的（**关键前提**）：
  · 全字表实测：s2t→t2s 不等价的简体字 3,562 / 20,902（17.04%）
  · 但**陈端生本正文实际只命中 32 字**（0.005%）：乾 x22、摺 x6、捱 x4
  · 且《榴花梦》步骤 B 已证明「opencc s2t 对一对多不可靠」，
    故本脚本**显式记录歧义字位置**（report.json 的 s2t_ambiguous），
    下游可据此降权或人工复核，而不是默默吞掉。

════════════════════════════════════════════════════════════════════
【陈端生本的结构实测（本轮新发现）】
════════════════════════════════════════════════════════════════════
与《榴花梦》晋江版（步骤 A）**同构但更复杂**——晋江版是一行=4韵句=2联的规整形态，
陈端生本是**韵文与散文混排**，且行内韵句数不定。

正文区 8,084 非空行、104,291 句段，句长分布：
    7字 65.37%  |  3字 15.94%  |  6字 3.51%  |  4字 3.24%
    5字 1.78%  |  8字 2.02%  |  9字 1.63%  |  10字 1.11%  |  >=11字 2.49%

**7 字 = 韵句**；**3 字 = 引首语（marker）**，实测 60 余种：
    自古云 / 我观来 / 真个是 / 这正是 / 但见那 / 虽然说 / 休惧怕 / 莫心惊 …

════════════════════════════════════════════════════════════════════
【联配对判据：下句锚定（diag_zy_couplet.py v2 实测定案）】
════════════════════════════════════════════════════════════════════
步骤 A 晋江版用「行内位序列按 (0,1)(2,3) 配对」，因为它行内形态高度规整。
陈端生本**行内韵句数不定、且散文穿插**，位序会被前文 marker 带偏。
本轮先用 v1 评测台试了四种规则（标点自洽率）：
    R1 严格位序（marker 占位）47.86% / R3 marker 不占位 78.48%
    R2 marker 配后句 82.83% / R4 标点驱动 91.24% / R7 状态机 91.85%
⚠️ **v1 评测台本身是循环论证**（模型按该约束构造 ⇒ 自洽必 100%），已作废。
v2 改用**独立于模型的观测**（正文 789,057 字 / 7,121 个韵文 run）：

    独立观测①：标点收尾项的字数分布
        「；」收尾 752 项 → **99.1% 是 7 字句** ⇒ 「；」是**上句收尾**
        「。」收尾 32,998 项 → **100.0% 是 7 字句** ⇒ 「。」是**下句收尾**
        「？」1,563 项 → 99.9% 7 字；「！」179 项 → 100% 7 字
        「，」收尾 52,065 项 → 62.1% 7 字、**30.8% 3 字** ⇒ 「，」兼作上句与引首语
    独立观测②：某标点之后紧跟项的字数分布
        「；」之后 745 项 → **98.5% 是 3 字项** ⇒ 「；」上句之后必接**引首语**
        「。」之后 30,526 项 → 82.1% 7 字、12.6% 3 字
    独立观测③：联形分布（本模型产出）
        **7x7 占 99.98%**（31,483/31,490）⇒ 配对与原书联律一致

⇒ **联的真实形态**：上句(以「，/；」收) + [可插入引首语] + 下句(以「。/？/！」收)。
   3 字引首语三种角色：
     ① 占上句位：上句位引首语 2,561 联（8.1%）
     ② 联内衬字：联内引首语 9,720 联（30.9%）
     ③ 段首引首/并列套语：不占联位
   **冒号结尾的短项是「提示语」**（诗曰 92/说道/但见那/内云，共 478 次），
   只引出下文，**不占联位**（与步骤 A 的「句云：」处理一致）。

⚠️ **必须消费式遍历**：配对后立即跳过已消费的项，否则「下句被重复配对」
   （实测 down_reused 43,889 ≫ paired 289 ⇒ 全错）。这是本脚本最容易踩的坑。

════════════════════════════════════════════════════════════════════
【输出】work/zy_trad_verses/（与步骤 A work/lhm_jj_verses/ 同构）
════════════════════════════════════════════════════════════════════
    verses.jsonl    韵句级：7 字韵句 + 句末标点 + 格位/缺口 + 行内序号
                    + 联内位置 + 联界标记 + 联内衬字
    couplets.jsonl  联级：由 verses 派生，每行一联（2 韵句 + 联末标点）
    markers.jsonl   3 字引首语（role=marker）+ 回目（role=title）
    prose.jsonl     散文片段
    report.json     质检统计（含 s2t 歧义清单）
    正文-繁體.txt    繁体正文纯文本（供人工通读）
    验收报告.txt     五项验收完整输出（由 verify_zy_trad_verses.py 生成）

【解释器】D:/Python/Python314/python.exe （纯标准库 + opencc）
"""

import config_paths as _cfg
import os
import re
import json
import argparse
from collections import Counter, defaultdict

BASE = _cfg.BASE
SRC = os.path.join(_cfg.NEWBOOK, r"再生缘-陈端生.txt")
OUT_DIR = os.path.join(BASE, "work", "zy_trad_verses")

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
MARKER_MAX_LEN = 4             # <=4 字视为引首语/marker
VERSE_LEN = 7                  # 韵句标准格数
TITLE_MAX = 10                 # 回目行的子段字数上限


def s2t(s):
    return CC.convert(s) if CC else s


def is_ascii_alnum(ch):
    """⚠️ Python 的 str.isalnum() 对**汉字也返回 True**（汉字属 Unicode Letter），
    因此判断「是否 ASCII 字母数字」必须显式加 is_ascii()。"""
    return ch.isascii() and ch.isalnum()


def normalize_punct(s):
    """半角标点 → 全角；夹在 ASCII 字母数字之间的保留原样（噪声字符）。"""
    out = []
    for i, ch in enumerate(s):
        if ch in HALF2FULL:
            prev = s[i - 1] if i > 0 else ""
            nxt = s[i + 1] if i + 1 < len(s) else ""
            if is_ascii_alnum(prev) and is_ascii_alnum(nxt):
                out.append(ch)
            else:
                out.append(HALF2FULL[ch])
        else:
            out.append(ch)
    return "".join(out)


def split_sentences(line):
    """按标点切句段，返回 [(core, tail)]。句段尾标点归属该句段。"""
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


TITLE_RE = re.compile(
    r"^\s*第([一二三四五六七八九十百零]+)\s*回[\s　]*(.*)$")
VOL_RE = re.compile(r"^\s*第([一二三四五六七八九十百零]+)\s*卷\s*$")
# 分隔线等纯符号行：不是回目
NOISE_RE = re.compile(r"^[\s\-=—_.*·．。]{4,}$")


def is_title_line(sents, raw_line):
    """回目 / 卷标行判定。

    ⚠️ 真实形态：「第一回　东斗君云霄被谪」——**回目与回目之间是全角空格**，
       而 split_sentences 不按空格切 ⇒ 整行成为一个句段（长度 > TITLE_MAX）。
       因此**必须先用正则整行匹配**，不能只看切分后的句段长度。
    （步骤 A 晋江版的回目是「8+8 字对句」形态，与本书不同。）

    判定优先级：
      ① 第N回 + 回目（整行正则）
      ② 第N卷（整行正则）
      ③ 兜底：整行无标点且全部句段 ≤ TITLE_MAX 字（且非纯符号行）
    """
    if NOISE_RE.match(raw_line):
        return False
    if TITLE_RE.match(raw_line) or VOL_RE.match(raw_line):
        return True
    bare = re.sub(r"[" + WHITESPACE + r"]+", "", raw_line)
    if not bare or PUN_ANY.search(bare):
        return False
    lens = [n_han_of(c) for c, _ in sents]
    return bool(lens) and max(lens) <= TITLE_MAX


def build(out_dir):
    raw = open(SRC, encoding="utf-8", errors="ignore").read()
    raw = normalize_punct(raw)

    st = Counter()
    st["marker_text_dist"] = Counter()
    st["verse_slot_dist"] = Counter()
    st["verse_han_dist"] = Counter()
    st["tail_punct_dist"] = Counter()
    st["couplet_shape"] = Counter()
    st["couplet_form"] = Counter()
    st["marker_type_dist"] = Counter()
    row_verse_dist = defaultdict(int)

    verses, couplets, markers, prose = [], [], [], []
    pending_up = []      # (up_rec, up_idx, dn_idx, lead_idx[], inner_idx[])
    # ⚠️⚠️ **键必须是 (行号, 行内下标)，不能用裸下标**（2026-10-30 修正）
    #   idx 是**行内** items 下标，每行都从 0 重新计数。
    #   若用裸 idx 作键且此 dict 跨行累积 ⇒ 后一行同下标的「下句」会**覆盖**
    #   前一行的记录 ⇒ 回填时取到**别的行**的下句 ⇒ 联整体张冠李戴。
    #   实测后果：31,488 联中几乎全部跨行错配（《笔生花》171 联中 120 联错）。
    pending_dn = {}      # (ln, dn_idx) -> down_rec

    # ---------- 切分区：序言区 / 正文区 ----------
    i_hui = raw.find("第一回")
    j_hui = raw.find("第一回", i_hui + 3) if i_hui >= 0 else -1
    head = raw[:i_hui] if i_hui > 0 else ""
    body = raw[j_hui:] if j_hui > 0 else (raw[i_hui:] if i_hui > 0 else raw)
    st["head_chars"] = len(head)
    st["body_chars"] = len(body)

    lines = body.split("\n")
    st["body_lines_total"] = len(lines)

    cur_hui = 0

    def new_verse(text, punct, line_no, ord_n, hui):
        rec = {
            "file": "再生缘-陈端生.txt", "line": line_no,
            "text": text, "punct": punct,
            "nchar": len(text), "n_slot": len(text),
            "gaps": [], "role": "verse", "anomaly": False,
            "ord_in_line": ord_n,
            "cells": list(text),
            "hui": hui,
        }
        return rec

    def new_marker(text, punct, line_no, ord_n, hui, mtype):
        return {
            "file": "再生缘-陈端生.txt", "line": line_no,
            "text": text, "punct": punct,
            "nchar": len(text), "n_slot": len(text),
            "marker_type": mtype, "ord_in_line": ord_n,
            "role": "marker", "hui": hui,
        }

    for ln, raw_line in enumerate(lines, 1):
        if not raw_line.strip():
            continue
        s = raw_line.strip()
        st["han_total"] += n_han_of(s)

        sents = split_sentences(s)

        # ---- 回目行 / 卷标行 ----
        if is_title_line(sents, s):
            mh = TITLE_RE.match(s)
            mv = VOL_RE.match(s)
            if mh:
                cur_hui += 1
                st["hui_total"] = cur_hui
                title_text = "第%s回" % mh.group(1)
                title_name = mh.group(2).strip()
                mtype = "回目"
            elif mv:
                title_text = "第%s卷" % mv.group(1)
                title_name = ""
                mtype = "卷标"
                st["vol_total"] += 1
            else:
                title_text = " ".join(c for c, _ in sents)
                title_name = ""
                mtype = "回目"
            markers.append({
                "file": "再生缘-陈端生.txt", "line": ln,
                "text": title_text, "title_name": title_name, "punct": "",
                "nchar": n_han_of(title_text + title_name),
                "n_slot": n_han_of(title_text + title_name),
                "marker_type": mtype, "ord_in_line": 0,
                "role": "title", "hui": cur_hui,
            })
            st["title_total"] += 1
            continue

        # ---- 正文行：先切分为「项」序列 ----
        # 项类型：V(7字韵句) / M(<=4字引首语) / T(提示语，尾冒号，不占联位) / P(散文)
        items = []
        for core, tail in sents:
            n_h = n_han_of(core)
            if n_h == VERSE_LEN:
                items.append(("V", core, tail))
            elif 0 < n_h <= MARKER_MAX_LEN and tail in ("，", "；"):
                items.append(("M", core, tail))
            elif 0 < n_h <= MARKER_MAX_LEN and tail == "：":
                items.append(("T", core, tail))     # 提示语：引出下文，不占联位
            else:
                items.append(("P", core, tail))

        # ---- 散文段抽取（连续的 P 与 T；提示语 T 也算散文侧，不占联位）----
        # ⚠️ prose 必须带 **ord_in_line**（该散文段在本行内的起始项序号），
        #    否则验收脚本按位置还原时无法把散文插回行内正确位置
        #    （会表现为「散文串到行尾」「提示语跑到行末」）。
        prose_run = []
        prose_start = 0

        def _flush_prose():
            nonlocal prose_run, prose_start
            if not prose_run:
                return
            txt = "".join(x[1] + x[2] for x in prose_run)
            prose.append({
                "file": "再生缘-陈端生.txt", "line": ln,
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

        # ---- 韵文段（连续的 V/M）：下句锚定配对 ----
        # 先把连续 V/M 切成 run（散文/提示语隔断），run 内做配对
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

        # ⚠️ ord_in_line 必须是**行内 item 全序**（items 的下标），
        #    不能是「verse/marker 计数器」——否则 prose 的序号与 verse 的序号
        #    不同口径，验收按位置还原时散文会插错位置
        #    （实测表现为「诗曰跑到行尾」「散文串到行中」）。
        row_verse_n = 0
        # 跨 run 的联不闭合（散文隔断 ⇒ 联不跨散文）
        for run in runs:
            used_up = set()
            # 记录本 run 内每个项的用途
            role = {}
            # --- ① 找出所有下句及其上句 ---
            pair_of = {}     # 上句 idx -> (下句 idx, lead_markers, inner_markers)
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
                up_idx = run[j][0]
                if run[j][1][0] != "V" or run[j][1][2] not in COUPLET_MID:
                    st["orphan_down"] += 1
                    continue
                if up_idx in used_up:
                    st["orphan_down"] += 1
                    continue
                used_up.add(up_idx)
                # 上句前置引首组（连续的 M）
                lead = []
                a = j - 1
                while a >= 0 and run[a][1][0] == "M":
                    lead.append(run[a][0])
                    a -= 1
                # 联内引首组（上句与下句之间的 M）
                inner = []
                b = j + 1
                while b < pos and run[b][1][0] == "M":
                    inner.append(run[b][0])
                    b += 1
                pair_of[up_idx] = (idx, lead, inner)
                role[up_idx] = "up"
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

            # --- ② 生成记录 ---
            for pos, (idx, (k, t, tl)) in enumerate(run):
                r = role.get(idx)
                if k == "V":
                    rec = new_verse(t, tl, ln, idx, cur_hui)
                    row_verse_n += 1
                    st["verse_total"] += 1
                    st["verse_slot_dist"][rec["n_slot"]] += 1
                    st["verse_han_dist"][rec["nchar"]] += 1
                    st["tail_punct_dist"][tl] += 1
                    if r == "up":
                        dn_idx, lead, inner = pair_of[idx]
                        rec["couplet_id"] = -1     # 稍后回填
                        rec["couplet_pos"] = 1
                        rec["couplet_end"] = False
                        rec["inline_markers"] = []
                        rec["lead_markers"] = []
                        pending_up.append((rec, idx, dn_idx, lead, inner))
                    elif r == "down":
                        rec["couplet_id"] = -1
                        rec["couplet_pos"] = 2
                        rec["couplet_end"] = True
                        pending_dn[(ln, idx)] = rec
                    else:
                        rec["couplet_id"] = -1
                        rec["couplet_pos"] = 0
                        rec["couplet_end"] = False
                        rec["orphan"] = True
                        st["orphan_verse"] += 1
                    verses.append(rec)
                else:
                    # M
                    if r == "inline":
                        mtype = "联内衬字"
                    elif r == "lead":
                        mtype = "上句位引首语"
                    elif tl == "：":
                        mtype = "提示语"
                    else:
                        mtype = "引首语"
                    mrec = new_marker(t, tl, ln, idx, cur_hui, mtype)
                    markers.append(mrec)
                    st["marker_total"] += 1
                    st["marker_text_dist"][t] += 1
                    st["marker_type_dist"][mtype] += 1
                    if mtype == "提示语":
                        st["marker_prompt"] += 1

        # 联级落盘（verse 记录已在 verses 里，按 couplet_id 回填）
        # 此处延迟到全局处理后，见下

        if row_verse_n:
            row_verse_dist[row_verse_n] += 1

    # ---------- 回填联级并落盘 ----------
    # markers 表按 (line, ord_in_line) 建索引，用于取引首语文本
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
        dn["lead_markers"] = []
        dn["inline_markers"] = rec["inline_markers"]
        couplets.append({
            "id": cid,
            "file": "再生缘-陈端生.txt", "line": rec["line"],
            "up": rec["text"], "down": dn["text"],
            "up_punct": rec["punct"], "down_punct": dn["punct"],
            "lead_markers": rec["lead_markers"],
            "inline_markers": rec["inline_markers"],
            "form": "tanci",
            "hui": rec["hui"],
        })

    # ---------- 落盘 ----------
    os.makedirs(out_dir, exist_ok=True)
    paths = {k: os.path.join(out_dir, k + ".jsonl")
             for k in ("verses", "couplets", "markers", "prose")}
    for key, recs in (("verses", verses), ("couplets", couplets),
                      ("markers", markers), ("prose", prose)):
        with open(paths[key], "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---------- s2t 歧义清单（下游降权/复核用） ----------
    # ⚠️⚠️ **口径修正（2026-10-30，重要）**
    #
    # 旧写法：
    #     ambset = { ch : t2s(s2t(ch)) != ch }     # 全字表 3,562 个
    # 这个集合里**简体字 0 个、全是繁体字**（繁体字 s2t 不变、t2s 会变 ⇒ 落选）。
    # 它测的是「繁体字在 t2s 下不可逆」，与「s2t 一对多歧义」**不是同一件事**，
    # 却曾被标为「s2t 歧义字」并据此得出「歧义面 0.00399%」的结论 ⇒ **该结论作废**。
    #
    # 正确口径（一对多歧义）：对简体字 c，设 T(c) = { t : t2s(t) = c }（繁体前身集）。
    #   |T(c)| ≥ 2 ⇒ c 的繁体写法不唯一（发→{發,髮}、里→{里,裏,裡}…）⇒ 真歧义。
    #
    # 三层：
    #   ① 歧义面 = 源文真简体字 ∩ 一对多歧义集 ⇒ 「需要选字形」的字数
    #   ② 选形待判 = 转换后落在 T(c)\{s2t 默认解} 的字 ⇒ 「与底本用字可能不一致」
    #   ③ 往返保真 = t2s(s2t(c)) != c ⇒ **转换本身引入错字**（最严重）
    # 实测《再生缘》：① 22,103 次 / 95 种（占正文 3.38%）；③ 0 个 ⇒ s2t 无损；
    #                ② 仅 10 次（乾）⇒ 逐条人工核对即可。
    if CC:
        cs = opencc.OpenCC("t2s")
        pre = defaultdict(set)
        for cp in range(0x4E00, 0x9FA6):
            t = chr(cp)
            c = cs.convert(t)
            if c != t:
                pre[c].add(t)
        ambset = {c: ts for c, ts in pre.items() if len(ts) >= 2}

        src_han = [c for c in body if HAN.match(c)]
        true_simp = [c for c in src_han if CC.convert(c) != c]
        st["han_true_simplified"] = len(true_simp)
        st["han_same_shape"] = len(src_han) - len(true_simp)

        amb_hit = Counter()
        for c in true_simp:
            if c in ambset:
                amb_hit[c] += 1
        st["s2t_ambiguous"] = amb_hit
        st["s2t_ambiguous_chars"] = len(amb_hit)
        st["s2t_ambiguous_total"] = sum(amb_hit.values())

        rt_bad = sorted({c for c in true_simp if cs.convert(CC.convert(c)) != c})
        st["s2t_roundtrip_fail_chars"] = len(rt_bad)
        st["s2t_roundtrip_fail_list"] = "".join(rt_bad)

        risky = set()
        for c, ts in ambset.items():
            risky |= (ts - {CC.convert(c)})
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
        "source": SRC,
        "files_total": 1,
        "han_total": st["han_total"],
        "head_chars": st["head_chars"],
        "body_chars": st["body_chars"],
        "body_lines_total": st["body_lines_total"],
        "hui_total": st["hui_total"],
        "vol_total": st["vol_total"],
        "verse_total": st["verse_total"],
        "verse_slot7_total": v7,
        "verse_slot7_ratio": round(v7 / max(1, st["verse_total"]), 6),
        "verse_slot_dist": dict(st["verse_slot_dist"]),
        "verse_han_dist": dict(st["verse_han_dist"]),
        "tail_punct_dist": dict(st["tail_punct_dist"]),
        "marker_total": st["marker_total"],
        "marker_type_dist": dict(st["marker_type_dist"]),
        "marker_prompt": st["marker_prompt"],
        "marker_text_dist": dict(st["marker_text_dist"].most_common(80)),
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

    # ---------- 繁体正文（纯文本，供人工通读） ----------
    trad_txt = os.path.join(out_dir, "正文-繁體.txt")
    with open(trad_txt, "w", encoding="utf-8") as f:
        f.write(s2t(body))

    print("=" * 78)
    print("《再生缘》繁体标注集构建完成")
    print("=" * 78)
    print("输出目录: %s" % out_dir)
    print()
    print("汉字总数      %d（序言区 %d / 正文区 %d）" %
          (st["han_total"], st["head_chars"], st["body_chars"]))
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
          (st["han_true_simplified"],
           100.0 * st["han_true_simplified"] / max(1, st["han_total"]),
           st["han_same_shape"],
           100.0 * st["han_same_shape"] / max(1, st["han_total"])))
    print("s2t 歧义面   %d 次 / %d 种（真简体∩一对多，占正文 %.4f%%）" %
          (st["s2t_ambiguous_total"], st["s2t_ambiguous_chars"],
           100.0 * st["s2t_ambiguous_total"] / max(1, st["han_total"])))
    print("  往返不保真 %d 个  ⇒ %s" %
          (st["s2t_roundtrip_fail_chars"],
           "s2t 无损 ✓" if st["s2t_roundtrip_fail_chars"] == 0 else "存在错字风险 ✗"))
    print("  选形待判   %d 次 / %d 种（与底本用字可能不一致）" %
          (st["s2t_pending_shape_total"], st["s2t_pending_shape_chars"]))
    print()
    print("行内韵句数分布 top10:", dict(sorted(row_verse_dist.items())[:10]))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DIR)
    a = ap.parse_args()
    build(a.out)


if __name__ == "__main__":
    main()
