#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
【源文级独立验证】联记录的上下句是否真在同一行、且下句紧随上句

════════════════════════════════════════════════════════════════════
【为什么必须回到源文验证】
════════════════════════════════════════════════════════════════════
产物内部自洽（couplet.down 文本 == 某 verse 的文本、line 字段一致）
**不能证明**联是对的：pending_dn 的键是**行内**下标，跨行碰撞后，
下句 verse 会被写到**别的行**去，产物里 line 字段仍各自"自洽"。

独立判据（只依赖源文 + 标点，不依赖构建器任何中间结构）：
  对联 (up, down)：
    ① up 与 down 必须都出现在联所属的那一行里；
    ② 在该行的**项序列**里，down 必须位于 up **之后**（且二者之间只允许有
       联内衬字，不允许有别的韵句）；
    ③ down 与 up 之间不得夹入其它韵句（否则联被拆断）。

本脚本自行从源文切项（复刻判据但独立实现），只用来**判定**产物对错。

【解释器】D:/Python/Python314/python.exe
"""
import config_paths as _cfg
import os
import re
import json
from collections import Counter, defaultdict

BASE = _cfg.BASE
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
END = set("。？！")
MID = set("，；")
PUNS = "，。？！；：、…—"
PUN_CLASS = "[" + re.escape(PUNS) + "]"

BSH_SRC = os.path.join(BASE, "work", "docx", "笔生花_精校本_第七回.txt")
ZY_SRC = os.path.join(_cfg.NEWBOOK, r"再生缘-陈端生.txt")


def normalize_punct(s):
    H2F = {".": "。", "?": "？", "!": "！", ",": "，", ";": "；", ":": "："}

    def is_alnum(ch):
        return ch.isascii() and ch.isalnum()
    o = []
    for i, ch in enumerate(s):
        if ch in H2F:
            prev = s[i - 1] if i > 0 else ""
            nxt = s[i + 1] if i + 1 < len(s) else ""
            o.append(ch if (is_alnum(prev) and is_alnum(nxt)) else H2F[ch])
        else:
            o.append(ch)
    return "".join(o)


def split_items(line):
    """独立切项：返回 [(core, tail)]，用 finditer 单次遍历（禁 re.split，会丢分隔符）。"""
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


def src_verse_index(raw):
    """返回 {(line, core): [(ord, tail), ...]}，只收 7 字韵句。"""
    idx = defaultdict(list)
    lines = normalize_punct(raw).split("\n")
    for ln, line in enumerate(lines, 1):
        if not line.strip():
            continue
        for i, (core, tail) in enumerate(split_items(line.strip())):
            if len(HAN.findall(core)) == 7:
                idx[(ln, core)].append((i, tail))
    return idx


def main():
    import opencc
    CC = opencc.OpenCC("s2t")

    for tag, src, out_dir in (("《笔生花》", BSH_SRC, os.path.join(BASE, "work", "bsh_gold")),
                               ("《再生缘》", ZY_SRC, os.path.join(BASE, "work", "zy_trad_verses"))):
        raw = open(src, encoding="utf-8", errors="ignore").read()

        # ⚠️ **行号基准必须与构建器一致**：
        #   《再生缘》的 line 是**正文区（body）内**的行号（序言被切掉），
        #   《笔生花》的 line 是全文件行号。
        if tag == "《再生缘》":
            i_hui = raw.find("第一回")
            j_hui = raw.find("第一回", i_hui + 3) if i_hui >= 0 else -1
            raw = raw[j_hui:] if j_hui > 0 else (raw[i_hui:] if i_hui >= 0 else raw)

        # ⚠️ **不做繁简归一**：产物 verses/couplets 存的是**原文**字形
        #    （只有 `正文-繁體.txt` 才是 s2t 后的版本）⇒ 直接与源文比对。
        #    （曾误加 s2t，导致再生缘 31,488 联全部「上句找不到」——假失败。）

        idx = src_verse_index(raw)
        # 源文**物理行序列**（含空行）——构建器的 line 是 enumerate(lines,1)
        # 的物理行号，**不是**有效行序号，基准必须与此一致。
        src_lines = raw.split("\n")
        couplets = [json.loads(l) for l in
                     open(os.path.join(out_dir, "couplets.jsonl"), encoding="utf-8")
                     if l.strip()]

        # 同名 verse 在同一行可能出现多次（重复句）→ 取**全部**出现位置逐一尝试
        ok = 0
        bad_same_line = 0      # 下句不在本行
        bad_order = 0         # 下句不在上句之后
        bad_intruder = 0      # 上下句之间夹了别的韵句
        bad_up_missing = 0
        examples = []

        for c in couplets:
            ln = c["line"]
            up_occ = idx.get((ln, c["up"]), [])
            dn_occ = idx.get((ln, c["down"]), [])
            if not up_occ:
                bad_up_missing += 1
                continue
            if not dn_occ:
                bad_same_line += 1
                if len(examples) < 6:
                    examples.append(("下句不在本行", c["id"], ln, c["up"], c["down"]))
                continue
            # 取**最近邻**匹配：⚠️ 同一行内可能有**完全相同的重复句**
            #   （实测 line 815 的 ord 52 与 ord 80 同为「含笑上前呼贵客」）。
            #   若取"第一个 do>uo"，会选到**前一次出现**的位置 ⇒ 误判"中间夹入韵句"。
            #   正确做法：枚举所有 (uo,do) 候选，取**中间无韵句**且间距最小者。
            best = None
            for uo, _ut in up_occ:
                for do, _dt in dn_occ:
                    if do <= uo:
                        continue
                    gap = do - uo
                    if best is None or gap < best[2]:
                        best = (uo, do, gap)
            if best is None:
                bad_order += 1
                if len(examples) < 6:
                    examples.append(("下句不在上句之后", c["id"], ln, c["up"], c["down"]))
                continue
            # 中间夹入韵句检查：用整行项序列判断
            # ⚠️ 行号基准：构建器的 line 是**物理行号**（enumerate(lines,1)，含空行），
            #    故须用 src_lines 的原始下标。
            if ln - 1 >= len(src_lines):
                bad_order += 1
                continue
            items = split_items(normalize_punct(src_lines[ln - 1].strip()))
            vords = [i for i, (core, _t) in enumerate(items)
                     if len(HAN.findall(core)) == 7]
            uo, do, _g = best
            if uo not in vords or do not in vords:
                bad_order += 1
                continue
            between = [x for x in vords if uo < x < do]
            if between:
                bad_intruder += 1
                if len(examples) < 6:
                    examples.append(("中间夹入韵句", c["id"], ln, c["up"], c["down"]))
                continue
            ok += 1

        print("=" * 74)
        print("%s  源文级独立验证（联总数 %d）" % (tag, len(couplets)))
        print("=" * 74)
        print("  ✓ 上下句同源行、顺序正确、中间无异韵句 : %d" % ok)
        print("  ✗ 上句在源文中找不到                   : %d" % bad_up_missing)
        print("  ✗ 下句不在该行（**跨行错配**）          : %d" % bad_same_line)
        print("  ✗ 下句不在上句之后（顺序错）            : %d" % bad_order)
        print("  ✗ 上下句之间夹入别的韵句（联被拆断）    : %d" % bad_intruder)
        tot_bad = bad_up_missing + bad_same_line + bad_order + bad_intruder
        print("  ⇒ 正确率 %.4f%%   %s" %
              (100.0 * ok / max(1, len(couplets)),
               "全部正确 ✓" if tot_bad == 0 else "存在系统性错配 ✗"))
        for e in examples:
            print("    %s：id=%d line=%d up=%r dn=%r" % e)
        print()


if __name__ == "__main__":
    main()
