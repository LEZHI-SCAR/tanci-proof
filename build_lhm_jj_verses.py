#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
榴花梦晋江版 → 弹词韵句标签集构建器（步骤 A · v2）

════════════════════════════════════════════════════════════════════
【实测结构（本脚本作者的实证结论，与旧文档描述有出入）】
  晋江版正文主形态：每行 28 个汉字 + 4 个标点，标准序列「，。，。」
  → 一行 = 4 个七字韵句 = **2 联**；**每个韵句自带标点**。
  → 一联 = 上句(，) + 下句(。/？/！)；联末标点为 。/？/！
  全书（125 卷韵文）：韵句 239,777，其中 7 字句 239,632（**99.94%**）

  ⚠️ 旧《交接手册》§6 步骤A 写「一行含 4 个韵句，且只有联末 1 个标点」——**错误**。
     实测每个韵句都有标点。这反而是好事：晋江版天然提供「句界 + 联界」两级真值。

【v2 修正的三处 v1 缺陷】
  ① 空格未拆：v1 只按标点切分，导致
       「第二套 虞美人 琵琶弹出锦香亭，」被并成 13 字一条，
       曲牌与正词混为一体。v2 按空格切子段，并识别「套数+曲牌」前缀。
  ② 缺字占位符被当成短句：v1 用「汉字数」判长短，
       「带了家丁人□□」(5字) 被当成异常句丢掉缺口位置。
       v2 引入**格位(slot)**概念：汉字与占位符各占 1 格，
       「带了家丁人□□」= 5字+2缺 = **7 格**，缺口位置逐格记录。
  ③ 联界只信行内位置：v2 增加标点校验与跨行联闭合，
       并显式记录 punct_conform（标点与格律是否一致）。

【占位符（缺字）实测】
  □×113  --×4(1格)  拉丁字母 f/W/m/M 各1  数字 1/9/3  ± @ " ― 各1
  规律：**占位符所在位置就是原书的缺字位置**，
       且「汉字数 + 占位符数 = 7」成立（个别例外已记入 anomaly）。

【标点讹误（重要质量发现）】
  标准形态「，。，。」只占 4 句行的 81%，其余是录入讹误：
      ，，，。   ← 联末「。」被误录成「，」
      ，。,。   ← 偶发替换
      ，。。。   ← 联末叠加
      ，。，·   ← 行末缺标点（原文缺字/漏录）
  → 联界**以行内偶数序号为主判据**（行级形态高度规整：4 句行占 94.5%），
    标点作为校验信号记录于 punct_conform，不静默改写。

【曲牌 / 套曲结构（重要发现）】
  弹词套曲行首常带套数与曲牌：
      第一套 鹊桥仙，琵琶弹出哭皇天，万古红颜同此恨，千秋薄命我为先。
      第二套 虞美人 琵琶弹出锦香亭，背负君亲知不免，此生岂忍失芳名！
  → 「第一套」「鹊桥仙」为 marker(role=marker)，正词为 verse。
  行首另有 3~4 字引子：「弹一套，一声轻，离情谱就醉花阴。」

【回目 / 诗题结构】
  每卷开头 2~3 行是回目对句，形态 **8+8 字**（空格分隔、无任何标点），
  与正文 7+7 字联在长度与标点两个维度上均可区分。

【散文区】
  001_《榴花梦》序、002_榴花梦自序以及题词、目录.txt → 散文类，不入韵句标签集，
  单独落 prose.jsonl 供步骤 C/D 参照。

【半角标点】
  原始文件混有半角 . ? ! , ; : ，归一化为全角；无法归一者（如夹在数字间）保留为噪声字符。

════════════════════════════════════════════════════════════════════
【输出】work/lhm_jj_verses/
    verses.jsonl    韵句级：7 字韵句 + 句末标点 + 格位/缺口 + 行内序号 + 联内位置 + 联界标记
    couplets.jsonl  联级：由 verses 派生，每行一联（2 韵句 + 联末标点）
    markers.jsonl   曲牌/套数标记(role=marker) 与回目/诗题(role=title)
    prose.jsonl     散文类片段
    report.json     质检统计

【解释器】D:/Python/Python314/python.exe （纯标准库）
"""

import os
import re
import json
import glob
import argparse
from collections import Counter, defaultdict

SRC_DIR = "D:/文稿夹/新书/榴花梦晋江版"
OUT_DIR = "D:/Program Files/WorkBuddy/bshtmp/work/lhm_jj_verses"

PROSE_FILES = {
    "001_《榴花梦》序.txt",
    "002_榴花梦自序以及题词.txt",
    "目录.txt",
}
FULLTEXT_MARK = "全文"

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
PUNS = "，。？！；：、…—"
PUN_CLASS = "[" + re.escape(PUNS) + "]"
PUN_ANY = re.compile(PUN_CLASS)
WHITESPACE = " \t　"
HALF2FULL = {".": "。", "?": "？", "!": "！", ",": "，", ";": "；", ":": "："}
COUPLET_END = "。？！"
MARKER_MAX_LEN = 4          # ≤4 字视为曲牌/套数标记
MARKER_PREFIX_MAX = 6       # 「套数+曲牌」前缀累计上限
MARKER_PUNCT = set("，,。.？?！!、：:")
DOUBLE_HYPHEN = re.compile(r"--+")


def is_couplet_end(tail):
    return bool(tail) and any(c in COUPLET_END for c in tail)


def normalize_punct(s):
    """半角标点 → 全角。夹在 ASCII 字母数字之间的保留原样（视为噪声字符）。

    ⚠️ 注意：Python 的 str.isalnum() 对**汉字也返回 True**，
       因此不能用它判断「前一个字符是字母数字」——必须显式要求 ASCII。
    """
    out = []
    for i, ch in enumerate(s):
        if ch in HALF2FULL:
            prev = s[i - 1] if i > 0 else ""
            nxt = s[i + 1] if i + 1 < len(s) else ""
            prev_alnum = prev.isascii() and prev.isalnum()
            next_alnum = nxt.isascii() and nxt.isalnum()
            if prev_alnum and next_alnum:
                out.append(ch)          # 如 "3.5"，保留
            else:
                out.append(HALF2FULL[ch])
        else:
            out.append(ch)
    return "".join(out)


def _is_placeholder(tok):
    """判断该缺口字符是否代表「原书缺字」（占 1 格），而非多余噪声。"""
    if tok.startswith("-"):        # -- 连字符占位（1 格）
        return True
    if tok == "□":                 # 白方块缺字占位
        return True
    if tok in ("―", "—", "─"):    # 横线占位
        return True
    return False


def tokenize(core):
    """
    把句段正文切成格位序列。
    返回 (tokens, n_han, gaps)
      tokens: [(kind, text)]  kind ∈ {"han","gap"}
      gaps:   [(slot_index, raw_text)]  缺口在格位序列中的下标与原始字符
    格位规则：汉字占 1 格；缺字占位符占 1 格；「--」连字符合并为 1 格。
    ⚠️ 句**末尾**的多余噪声（如「勿屈人&」）不占格、直接删除；
       句中的噪声（f/W/m/M/?/数字）视为原书缺字，占 1 格。
    """
    tokens = []
    i = 0
    n = len(core)
    while i < n:
        m = DOUBLE_HYPHEN.match(core, i)
        if m:
            tokens.append(("gap", m.group(0)))
            i = m.end()
            continue
        ch = core[i]
        if HAN.match(ch):
            tokens.append(("han", ch))
        elif ch in PUNS:
            pass                      # 标点不占格
        else:
            tokens.append(("gap", ch))
        i += 1
    # 末尾多余噪声删除
    while tokens and tokens[-1][0] == "gap" and not _is_placeholder(tokens[-1][1]):
        tokens.pop()
    n_han = sum(1 for k, _ in tokens if k == "han")
    gaps = [(idx, t) for idx, (k, t) in enumerate(tokens) if k == "gap"]
    return tokens, n_han, gaps


def tokens_text(tokens):
    return "".join(t for k, t in tokens if k == "han")


def split_sentences(line):
    """按标点切句段。返回 [(core, tail)]"""
    parts = re.split(r"(?<=" + PUN_CLASS + r")", line)
    res = []
    for seg in parts:
        seg = seg.strip()
        if not seg:
            continue
        m = re.search(PUN_CLASS + r"$", seg)
        tail = m.group(0) if m else ""
        core = (seg[: m.start()] if m else seg).strip()
        if not core:
            continue
        res.append((core, tail))
    return res


def split_subs(sents):
    """句段再按空格切子段。句段尾标点只归属其最后一个子段。"""
    out = []
    for core, tail in sents:
        subs = [x for x in re.split(r"[" + WHITESPACE + r"]+", core) if x]
        if not subs:
            continue
        for i, sub in enumerate(subs):
            out.append((sub, tail if i == len(subs) - 1 else ""))
    return out


def is_title_line(subs, raw_line):
    """
    回目 / 诗题行判定。三种形态：
      ① 卷名：单子段且 ≤5 字（「第一卷」「第十九卷」）
      ② 回目对句：两个子段且均为 8 字（「唐天子建储安国本，贤小姐园中争宝剑」
         或「重友谊罗锦魁求仙 桂碧芳月夜退妖邪」——逗号分隔与空格分隔两种）
      ③ 兜底：整行无任何标点且所有子段 ≤8 字
         ⚠️ 必须用**原始行**判断有无标点；子段是拼接产物，标点已被丢弃。
    正文联为 7+7 字，故与以上形态在长度维度上不冲突。
    """
    lens = [len(HAN.findall(c)) for c, _ in subs]
    if not lens:
        return False
    if len(lens) == 1 and lens[0] <= 5:
        return True
    if len(lens) == 2 and lens[0] == 8 and lens[1] == 8:
        return True
    bare = re.sub(r"[" + WHITESPACE + r"]+", "", raw_line)
    # 整行无任何标点 → 非韵文标题行。三类实例：
    #   诗题+曲牌+署名：虎丘月夜泛舟调寄丑奴儿梅世忠
    #   卷首长回目联：喜承恩皇宫重领宴桓琼卿奉诏上皇京骇恶梦綺阁预担忧秦得美貪财求龙府
    #   空格分隔回目：重友谊罗锦魁求仙 桂碧芳月夜退妖邪
    if not PUN_ANY.search(bare):
        return True
    return False


def classify_segment(core, tail, is_line_head):
    """
    判定一个句段 → [(kind, payload, own_tail)]
      kind ∈ {"marker","verse"}
      payload: {"text","tokens","n_han","n_slot","gaps"}
      own_tail: 该子段自身的尾标点（句段尾标点只归属最后一个子段）
    """
    subs = [x for x in re.split(r"[" + WHITESPACE + r"]+", core) if x]
    if not subs:
        return []

    def sub_tail_at(i):
        return tail if i == len(subs) - 1 else ""

    out = []
    if len(subs) == 1:
        toks, n_han, gaps = tokenize(subs[0])
        payload = {"text": tokens_text(toks), "tokens": toks,
                   "n_han": n_han, "n_slot": len(toks), "gaps": gaps}
        if n_han == 7:
            out.append(("verse", payload, tail))
        elif n_han <= MARKER_MAX_LEN and (tail in MARKER_PUNCT or not tail):
            out.append(("marker", payload, tail))
        else:
            out.append(("verse", payload, tail))
        return out

    # 多子段：先看合并后是否为 7 的倍数（空格来自折叠换行）
    merged, _, _ = tokenize(re.sub(r"[" + WHITESPACE + r"]+", "", core))
    if merged and len(merged) % 7 == 0:
        # 整句合并为一个/多个 verse
        for k in range(0, len(merged), 7):
            grp = merged[k:k + 7]
            gaps = [(i, t) for i, (kk, t) in enumerate(grp) if kk == "gap"]
            out.append(("verse", {"text": tokens_text(grp), "tokens": grp,
                                  "n_han": sum(1 for kk, _ in grp if kk == "han"),
                                  "n_slot": len(grp), "gaps": gaps}, tail))
        return out

    # 否则：贪心取「套数+曲牌」前缀作 marker，剩余作 verse
    head = []
    acc = 0
    for idx, sub in enumerate(subs):
        toks, n_han, gaps = tokenize(sub)
        st = sub_tail_at(idx)
        if n_han <= MARKER_MAX_LEN and acc + n_han <= MARKER_PREFIX_MAX \
                and (st in MARKER_PUNCT or not st):
            head.append((sub, st))
            acc += n_han
        else:
            break
    # 同一句段内的连续 marker 合并为**一个位**：
    #   「第一套 鹊桥仙，」是 1 个曲牌位（套数+曲牌名），不是 2 个位。
    #   合并后 L141 的位序列 = [曲牌, verse, verse, verse] = 4 位 = 2 联 ✓
    if head:
        texts = [t for t, _ in head]
        n_han = 0
        n_slot = 0
        for t in texts:
            tk, nh, _ = tokenize(t)
            n_han += nh
            n_slot += len(tk)
        out.append(("marker",
                    {"text": " ".join(texts), "tokens": [],
                     "n_han": n_han, "n_slot": n_slot, "gaps": []},
                    head[-1][1]))
    rest = subs[len(head):]
    if rest:
        joined = "".join(rest)
        toks, n_han, gaps = tokenize(joined)
        out.append(("verse", {"text": tokens_text(toks), "tokens": toks,
                              "n_han": n_han, "n_slot": len(toks), "gaps": gaps}, tail))
    return out


def _couplet_form(a, b):
    """联体形态：含 4 字叠句 marker 的联属「词」（如《丑奴儿令》7-4-4-7 格），
    其余为「弹词」。词的叠句并非半联，训练时应与弹词分开。"""
    for sl in (a, b):
        if sl["kind"] == "marker" and sl["rec"].get("nchar") == 4:
            return "ci"
    return "tanci"


def build(out_dir):
    files = sorted(
        f for f in glob.glob(os.path.join(SRC_DIR, "*.txt"))
        if FULLTEXT_MARK not in os.path.basename(f)
    )
    os.makedirs(out_dir, exist_ok=True)

    verses, couplets, markers, prose = [], [], [], []

    st = {
        "files_total": len(files), "files_verse": 0, "files_prose": 0,
        "han_total": 0, "verse_total": 0, "marker_total": 0, "title_total": 0,
        "verse_slot_dist": Counter(), "verse_han_dist": Counter(),
        "tail_punct_dist": Counter(),
        "anomaly_total": 0, "anomaly_samples": [],
        "gap_verse_total": 0, "gap_char_total": 0, "gap_char_dist": Counter(),
        "gap_slot_dist": Counter(),
        "title_lines": 0, "half_punct_fixed": 0, "space_merged_lines": 0,
        "couplet_total": 0, "couplet_shape": Counter(),
        "cross_line_couplet": 0, "orphan_tail": 0, "marker_prompt": 0,
        "punct_conform": Counter(), "punct_conform_bad_samples": [],
        "row_verse_cnt": Counter(),
        "marker_text_dist": Counter(),
        "per_file": {},
    }

    for path in files:
        base = os.path.basename(path)
        raw_lines = open(path, encoding="utf-8").read().split("\n")
        fixed = []
        for ln in raw_lines:
            n = normalize_punct(ln)
            if n != ln:
                st["half_punct_fixed"] += 1
            fixed.append(n)

        # ---------------- 散文区 ----------------
        if base in PROSE_FILES:
            st["files_prose"] += 1
            f_han = 0
            for ln, line in enumerate(fixed, 1):
                s = line.strip().lstrip("\ufeff")
                if not s:
                    continue
                han = HAN.findall(s)
                if not han:
                    continue
                f_han += len(han)
                for core, tail in split_sentences(s):
                    toks, n_han, gaps = tokenize(core)
                    prose.append({"file": base, "line": ln,
                                  "text": tokens_text(toks), "punct": tail,
                                  "nchar": n_han, "kind": "prose"})
            st["han_total"] += f_han
            st["per_file"][base] = {"kind": "prose", "han": f_han}
            continue

        # ---------------- 韵文区 ----------------
        st["files_verse"] += 1
        f_han = 0
        f_verse = 0
        file_rows = []          # 该卷的 (line, [verse records]) 序列

        for ln, line in enumerate(fixed, 1):
            s = line.strip().lstrip("\ufeff")
            if not s:
                continue
            han = HAN.findall(s)
            if not han:
                continue
            nhan = len(han)
            st["han_total"] += nhan
            f_han += nhan

            # --- 回目 / 诗题行判定（三种形态：卷名 / 8+8 回目对句 / 无标点兜底） ---
            subs = split_subs(split_sentences(s))
            if is_title_line(subs, s):
                st["title_lines"] += 1
                for ord_n, (sub, _tail) in enumerate(subs):
                    toks, n_han, gaps = tokenize(sub)
                    markers.append({"file": base, "line": ln,
                                    "text": tokens_text(toks), "punct": "",
                                    "nchar": n_han, "n_slot": len(toks),
                                    "ord_in_line": ord_n,
                                    "role": "title"})
                    st["title_total"] += 1
                continue

            # --- 正文行 ---
            row = []
            slots = []          # 行内位序列：marker 与 verse 共同占位
            ord_n = 0           # 行内出现顺序（回溯还原原文用）
            for core, tail in split_sentences(s):
                for kind, payload, own_tail in classify_segment(core, tail, not row):
                    if kind == "marker":
                        mtype = "叠句" if payload["n_han"] == 4 else "曲牌/套数/引首"
                        mrec = {"file": base, "line": ln,
                                "text": payload["text"], "punct": own_tail,
                                "nchar": payload["n_han"],
                                "n_slot": payload["n_slot"],
                                "marker_type": mtype,
                                "ord_in_line": ord_n,
                                "role": "marker"}
                        markers.append(mrec)
                        st["marker_total"] += 1
                        st["marker_text_dist"][payload["text"]] += 1
                        # 提示语（尾冒号，如「句云：」）不占联位，只是引出下文
                        if own_tail == "：":
                            st["marker_prompt"] += 1
                        else:
                            slots.append({"kind": "marker", "rec": mrec})
                        ord_n += 1
                    else:
                        toks = payload["tokens"]
                        is7 = (payload["n_slot"] == 7)
                        rec = {
                            "file": base, "line": ln,
                            "text": payload["text"], "punct": own_tail,
                            "nchar": payload["n_han"], "n_slot": payload["n_slot"],
                            "gaps": [{"slot": g[0], "ch": g[1]} for g in payload["gaps"]],
                            "role": "verse", "anomaly": not is7,
                            "ord_in_line": ord_n,
                            # cells：格位序列，缺字以 ▯ 占位
                            "cells": [
                                t if k == "han" else ("▯" if t == "--" else t)
                                for k, t in toks
                            ],
                        }
                        row.append(rec)
                        slots.append({"kind": "verse", "rec": rec})
                        ord_n += 1
                        f_verse += 1
                        st["verse_total"] += 1
                        st["verse_slot_dist"][payload["n_slot"]] += 1
                        st["verse_han_dist"][payload["n_han"]] += 1
                        st["tail_punct_dist"][own_tail] += 1
                        if payload["gaps"]:
                            st["gap_verse_total"] += 1
                            st["gap_char_total"] += len(payload["gaps"])
                            st["gap_slot_dist"][payload["n_slot"]] += 1
                            for _, g in payload["gaps"]:
                                st["gap_char_dist"][g] += 1
                        if not is7:
                            st["anomaly_total"] += 1
                            if len(st["anomaly_samples"]) < 60:
                                st["anomaly_samples"].append(
                                    {"file": base, "line": ln, "text": payload["text"],
                                     "punct": own_tail, "n_han": payload["n_han"],
                                     "n_slot": payload["n_slot"]})

            if row:
                st["row_verse_cnt"][len(row)] += 1
                if len(slots) % 2 == 1:
                    st["space_merged_lines"] += 1
                file_rows.append((ln, slots, row))

        # ---------- 联级派生：行内位序列（含 marker）偶数位配对 + 跨行闭合 ----------
        # 套曲行结构：「第一套 鹊桥仙」为 marker，却占据联1的上句位，
        #   行内位序列 = [marker, verse, verse, verse] 共 4 位 = 2 联。
        #   因此 marker 必须纳入位序列参与配对，不能只数 verse。
        for ln, slots, row in file_rows:
            line_tail = row[-1]["punct"]
            for i, sl in enumerate(slots):
                rec = sl["rec"]
                rec["idx_in_line"] = i
                rec["slot_kind"] = sl["kind"]
                rec["couplet_pos"] = 2 if (i % 2 == 1) else 1
                rec["couplet_end"] = (i % 2 == 1)
                if sl["kind"] != "verse":
                    continue
                if rec["couplet_end"]:
                    ok = is_couplet_end(rec["punct"])
                    st["punct_conform"]["联末-标点为联末符" if ok
                                        else "联末-标点非联末符"] += 1
                    if not ok and len(st["punct_conform_bad_samples"]) < 20:
                        st["punct_conform_bad_samples"].append(
                            {"file": base, "line": ln, "idx_in_line": i,
                             "text": rec["text"], "punct": rec["punct"]})
                else:
                    ok = (rec["punct"] == "，")
                    st["punct_conform"]["联内-标点为逗号" if ok
                                        else "联内-标点非逗号"] += 1
            for rec in row:
                rec["line_tail_punct"] = line_tail

        # 跨行联：位数为奇数时，末位与下一行首位相配
        #   ⚠️ 但末位若**已以联末标点收尾**，说明它自成联末，不应跨行
        #     （如「醒来惟有泪沾裳。」后接新套引首「思往事，」）
        for ri in range(len(file_rows) - 1):
            ln, slots, row = file_rows[ri]
            nln, nslots, nrow = file_rows[ri + 1]
            if len(slots) % 2 != 1 or not nslots:
                continue
            if is_couplet_end(slots[-1]["rec"].get("punct", "")):
                continue          # 末位自成联末，不跨行
            up = slots[-1]["rec"]
            dn = nslots[0]["rec"]
            couplets.append({
                "file": base, "line": ln, "line_down": nln,
                "up": up["text"], "down": dn["text"],
                "up_punct": up["punct"], "down_punct": dn["punct"],
                "up_kind": slots[-1]["kind"], "down_kind": nslots[0]["kind"],
                "nchar": [up.get("nchar"), dn.get("nchar")],
                "n_slot": [up.get("n_slot"), dn.get("n_slot")],
                "form": _couplet_form(slots[-1], nslots[0]),
                "cross_line": True,
            })
            up["couplet_id"] = len(couplets) - 1
            dn["couplet_id"] = len(couplets) - 1
            dn["couplet_pos"] = 2
            dn["couplet_end"] = True
            dn["idx_in_line"] = 0
            st["couplet_total"] += 1
            st["cross_line_couplet"] += 1
            st["couplet_shape"]["%s+%s" % (up.get("n_slot"), dn.get("n_slot"))] += 1

        for ln, slots, row in file_rows:
            i = 0
            while i + 1 < len(slots):
                up = slots[i]["rec"]
                dn = slots[i + 1]["rec"]
                couplets.append({
                    "file": base, "line": ln, "line_down": ln,
                    "up": up["text"], "down": dn["text"],
                    "up_punct": up["punct"], "down_punct": dn["punct"],
                    "up_kind": slots[i]["kind"], "down_kind": slots[i + 1]["kind"],
                    "nchar": [up.get("nchar"), dn.get("nchar")],
                    "n_slot": [up.get("n_slot"), dn.get("n_slot")],
                    "form": _couplet_form(slots[i], slots[i + 1]),
                    "cross_line": False,
                })
                up["couplet_id"] = len(couplets) - 1
                dn["couplet_id"] = len(couplets) - 1
                st["couplet_total"] += 1
                st["couplet_shape"]["%s+%s" % (up.get("n_slot"), dn.get("n_slot"))] += 1
                i += 2
            # 末位未配对（且不是跨行联起点）→ 记为孤立联尾
            if i < len(slots):
                slots[i]["rec"]["couplet_end"] = True
                slots[i]["rec"]["couplet_pos"] = 2
                st["orphan_tail"] += 1

        for rec in (r for _, _s, row in file_rows for r in row):
            verses.append(rec)

        st["per_file"][base] = {"kind": "verse", "han": f_han, "verse": f_verse}

    # ---------------- 落盘 ----------------
    paths = {k: os.path.join(out_dir, k + ".jsonl")
             for k in ("verses", "couplets", "markers", "prose")}
    paths["report"] = os.path.join(out_dir, "report.json")
    for key, recs in (("verses", verses), ("couplets", couplets),
                      ("markers", markers), ("prose", prose)):
        with open(paths[key], "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    v7 = st["verse_slot_dist"][7]
    rep = {
        "files_total": st["files_total"], "files_verse": st["files_verse"],
        "files_prose": st["files_prose"], "han_total": st["han_total"],
        "verse_total": st["verse_total"], "verse_slot7_total": v7,
        "verse_slot7_ratio": round(v7 / max(1, st["verse_total"]), 6),
        "verse_slot_dist": dict(st["verse_slot_dist"]),
        "verse_han_dist": dict(st["verse_han_dist"]),
        "tail_punct_dist": dict(st["tail_punct_dist"]),
        "marker_total": st["marker_total"],
        "marker_text_dist": dict(st["marker_text_dist"].most_common(60)),
        "title_total": st["title_total"], "title_lines": st["title_lines"],
        "anomaly_total": st["anomaly_total"], "anomaly_samples": st["anomaly_samples"],
        "gap_verse_total": st["gap_verse_total"],
        "gap_char_total": st["gap_char_total"],
        "gap_char_dist": dict(st["gap_char_dist"]),
        "gap_slot_dist": dict(st["gap_slot_dist"]),
        "half_punct_fixed": st["half_punct_fixed"],
        "row_verse_cnt": dict(st["row_verse_cnt"].most_common(20)),
        "couplet_total": st["couplet_total"],
        "couplet_shape": dict(st["couplet_shape"]),
        "cross_line_couplet": st["cross_line_couplet"],
        "orphan_tail": st["orphan_tail"],
        "punct_conform": dict(st["punct_conform"]),
        "punct_conform_bad_samples": st["punct_conform_bad_samples"],
        "prose_fragments": len(prose),
        "per_file": st["per_file"],
    }
    with open(paths["report"], "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DIR)
    a = ap.parse_args()
    rep = build(a.out)
    print("=== 榴花梦晋江版 · 弹词韵句标签集 构建完成 (v2) ===")
    print("卷文件 %d（韵文 %d / 散文 %d）" % (
        rep["files_total"], rep["files_verse"], rep["files_prose"]))
    print("汉字总数 %d" % rep["han_total"])
    print("韵句总数 %d，7 格句 %d（%.2f%%）" % (
        rep["verse_total"], rep["verse_slot7_total"], rep["verse_slot7_ratio"] * 100))
    print("格位分布:", rep["verse_slot_dist"])
    print("含缺口韵句 %d，缺口字符 %d：%s" % (
        rep["gap_verse_total"], rep["gap_char_total"], rep["gap_char_dist"]))
    print("曲牌/套数标记 %d（不同文本 %d）" % (
        rep["marker_total"], len(rep["marker_text_dist"])))
    print("回目片段 %d（回目行 %d）" % (rep["title_total"], rep["title_lines"]))
    print("句末标点:", rep["tail_punct_dist"])
    print("异常韵句 %d" % rep["anomaly_total"])
    print("联总数 %d（跨行联 %d）" % (
        rep["couplet_total"], rep["cross_line_couplet"]))
    print("联形态:", rep["couplet_shape"])
    print("标点-格律一致:", rep["punct_conform"])
    print("行内韵句数分布 TOP10:", rep["row_verse_cnt"])
    print("输出目录:", a.out)
