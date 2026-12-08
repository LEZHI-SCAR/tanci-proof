#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
联记录源文级校验（共享模块，被 verify_zy_trad_verses.py / verify_bsh_gold.py 复用）

════════════════════════════════════════════════════════════════════
【为什么必须独立于构建器】
════════════════════════════════════════════════════════════════════
产物内部自洽（couplet.down 文本 == 某 verse 的文本、line 字段各自一致）
**不能证明**联是对的 —— 2026-10-30 实测踩坑：
  · `pending_dn` 用**行内下标**作键却跨行累积 ⇒ 后一行同下标的"下句"
    覆盖前一行 ⇒ 回填时取到**别的行**的下句；
  · 而产物里 line 字段仍"自洽" ⇒ 常规验收（查长度、查标点、查引用存在性）
    **全部通过**，31,488 联几乎全部张冠李戴（错配率 99.1%）；
  · 破局靠「**回到源文**独立复核」：上下句必须同源行、下句在后、
    中间不得夹入别的韵句。

本模块只依赖 **源文 + 标点** 重新切项，独立判定产物的联是否正确。

【两个易错点（本模块已处理，勿回退）】
  ① 行号基准：构建器的 line 是 `enumerate(lines, 1)` 的**物理行号**（含空行），
     《再生缘》还额外只取正文区（body）—— 两处都必须与构建器一致。
  ② 重复句：同一行内可能存在**完全相同**的韵句（实测 line 815 的 ord 52
     与 ord 80 同为「含笑上前呼贵客」）。取匹配时必须用**最近邻**，
     否则会选到前一次出现处 ⇒ 误判"中间夹入韵句"。
  ③ 不做繁简归一：产物 verses/couplets 存的是**原文**字形，
     只有 `正文-繁體.txt` 才是 s2t 后的版本。

【解释器】D:/Python/Python314/python.exe
"""
import re
from collections import defaultdict

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
END = set("。？！")
MID = set("，；")
PUNS = "，。？！；：、…—"
PUN_CLASS = "[" + re.escape(PUNS) + "]"

HALF2FULL = {".": "。", "?": "？", "!": "！", ",": "，", ";": "；", ":": "："}


def _is_alnum(ch):
    """⚠️ str.isalnum() 对汉字也返回 True，必须显式 is_ascii()。"""
    return ch.isascii() and ch.isalnum()


def normalize_punct(s):
    o = []
    for i, ch in enumerate(s):
        if ch in HALF2FULL:
            prev = s[i - 1] if i > 0 else ""
            nxt = s[i + 1] if i + 1 < len(s) else ""
            o.append(ch if (_is_alnum(prev) and _is_alnum(nxt)) else HALF2FULL[ch])
        else:
            o.append(ch)
    return "".join(o)


def split_items(line):
    """切项：finditer 单次遍历（**禁用 re.split** —— 会丢弃分隔符）。"""
    out = []
    pos = 0
    n = len(line)
    while pos < n:
        m = re.compile(PUN_CLASS).search(line, pos)
        if m:
            core = line[pos:m.start()]
            tail = m.group(0)
            pos = m.end()
        else:
            core = line[pos:]
            tail = ""
            pos = n
        core = core.strip()
        if core:
            out.append((core, tail))
    return out


def build_line_index(raw):
    """{(物理行号, 韵句文本): [(项序号, 尾标点), ...]}，只收 7 字韵句。"""
    idx = defaultdict(list)
    lines = normalize_punct(raw).split("\n")
    for ln, line in enumerate(lines, 1):
        if not line.strip():
            continue
        for i, (core, tail) in enumerate(split_items(line.strip())):
            if len(HAN.findall(core)) == 7:
                idx[(ln, core)].append((i, tail))
    return idx


def verify_couplets(raw, couplets, body_only=False):
    """
    源文级独立校验联记录。

    参数
      raw        : 源文全文（若 body_only=True，则传**已切出的正文区**）
      couplets   : 产物联列表（字段 up/down/line/up_punct/down_punct）
      body_only  : 产物 line 是否以 body 区为基准（再生缘=True，笔生花=False）

    返回 (ok, stats, examples)
      stats 键：total / ok / up_missing / cross_line / order / intruder
    """
    if body_only:
        i_hui = raw.find("第一回")
        j_hui = raw.find("第一回", i_hui + 3) if i_hui >= 0 else -1
        raw = raw[j_hui:] if j_hui > 0 else (raw[i_hui:] if i_hui >= 0 else raw)

    idx = build_line_index(raw)
    src_lines = raw.split("\n")          # 物理行序列（含空行），与构建器 line 基准一致

    st = {"total": len(couplets), "ok": 0, "up_missing": 0,
          "cross_line": 0, "order": 0, "intruder": 0}
    examples = []

    for c in couplets:
        ln = c["line"]
        up_occ = idx.get((ln, c["up"]), [])
        dn_occ = idx.get((ln, c["down"]), [])
        if not up_occ:
            st["up_missing"] += 1
            if len(examples) < 6:
                examples.append(("上句在源文中找不到", c.get("id"), ln,
                                 c["up"], c["down"]))
            continue
        if not dn_occ:
            st["cross_line"] += 1
            if len(examples) < 6:
                examples.append(("下句不在该行（跨行错配）", c.get("id"), ln,
                                 c["up"], c["down"]))
            continue
        # 最近邻匹配（处理同句重复出现）
        best = None
        for uo, _ut in up_occ:
            for do, _dt in dn_occ:
                if do <= uo:
                    continue
                gap = do - uo
                if best is None or gap < best[2]:
                    best = (uo, do, gap)
        if best is None:
            st["order"] += 1
            if len(examples) < 6:
                examples.append(("下句不在上句之后", c.get("id"), ln,
                                 c["up"], c["down"]))
            continue
        if ln - 1 >= len(src_lines):
            st["order"] += 1
            continue
        items = split_items(normalize_punct(src_lines[ln - 1].strip()))
        vords = [i for i, (core, _t) in enumerate(items)
                 if len(HAN.findall(core)) == 7]
        uo, do, _g = best
        if uo not in vords or do not in vords:
            st["order"] += 1
            continue
        if any(uo < x < do for x in vords):
            st["intruder"] += 1
            if len(examples) < 6:
                examples.append(("上下句之间夹入别的韵句", c.get("id"), ln,
                                 c["up"], c["down"]))
            continue
        st["ok"] += 1

    return st["ok"], st, examples


def format_report(ok, st, examples, indent="  "):
    out = []
    out.append("%s✓ 上下句同源行、顺序正确、中间无异韵句 : %d" % (indent, ok))
    out.append("%s✗ 上句在源文中找不到                   : %d" % (indent, st["up_missing"]))
    out.append("%s✗ 下句不在该行（**跨行错配**）          : %d" % (indent, st["cross_line"]))
    out.append("%s✗ 下句不在上句之后（顺序错）            : %d" % (indent, st["order"]))
    out.append("%s✗ 上下句之间夹入别的韵句（联被拆断）    : %d" % (indent, st["intruder"]))
    bad = st["up_missing"] + st["cross_line"] + st["order"] + st["intruder"]
    out.append("%s⇒ 正确率 %.4f%%   %s" %
               (indent, 100.0 * ok / max(1, st["total"]),
                "全部正确 ✓" if bad == 0 else "存在系统性错配 ✗（%d 处）" % bad))
    for e in examples:
        out.append("%s  %s：id=%s line=%s up=%r dn=%r" % (indent, e[0], e[1], e[2], e[3], e[4]))
    return out
