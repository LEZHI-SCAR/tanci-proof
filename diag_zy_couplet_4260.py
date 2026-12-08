#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
单联精查：再生缘 id=4260 / line=815
  up='含笑上前呼贵客'  dn='前途可见我家君'
现象：上下句之间夹入了别的韵句。

【要判定的】
  这是（a）构建器仍有的错配缺陷，还是（b）源文本身「串列」——
  一行里有多韵句连续排布，中间那条其实属于**另一联**，被本联跨过去了？

判据：把该行完整切项并打印，逐项标注（韵句/引首语/散文），
      再看配对是否满足「下句锚定」的原始规则。

【解释器】D:/Python/Python314/python.exe
"""
import os
import re
import json
from collections import Counter, defaultdict

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
ZY_SRC = r"D:\文稿夹\新书\再生缘-陈端生.txt"
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
END = set("。？！")
MID = set("，；")
PUNS = "，。？！；：、…—"
PUN_CLASS = "[" + re.escape(PUNS) + "]"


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


def main():
    raw = open(ZY_SRC, encoding="utf-8", errors="ignore").read()
    i_hui = raw.find("第一回")
    j_hui = raw.find("第一回", i_hui + 3) if i_hui >= 0 else -1
    body = raw[j_hui:] if j_hui > 0 else (raw[i_hui:] if i_hui >= 0 else raw)
    lines = body.split("\n")

    target_line = 815
    print("=== 源文 line %d 全文 ===" % target_line)
    print(repr(lines[target_line - 1]))
    print()

    items = split_items(normalize_punct(lines[target_line - 1].strip()))
    print("=== 切项 ===")
    vords = []
    for i, (core, tail) in enumerate(items):
        n = len(HAN.findall(core))
        if n == 7:
            kind = "韵句"
            vords.append(i)
        elif 0 < n <= 4 and tail in ("，", "；"):
            kind = "引首语"
        elif 0 < n <= 4 and tail == "：":
            kind = "提示语"
        else:
            kind = "散文"
        print("  ord %-3d [%s] %-4d字 %r %r" % (i, kind, n, core, tail))

    print()
    print("=== 该行韵句序 ===")
    for k, i in enumerate(vords):
        print("  V#%-2d ord %-3d %r %r" % (k, i, items[i][0], items[i][1]))

    # 产物里的联
    cs = [json.loads(l) for l in
          open(os.path.join(BASE, "work", "zy_trad_verses", "couplets.jsonl"),
               encoding="utf-8") if l.strip()]
    vs = [json.loads(l) for l in
          open(os.path.join(BASE, "work", "zy_trad_verses", "verses.jsonl"),
               encoding="utf-8") if l.strip()]
    print()
    print("=== 产物中 line=%d 的联 ===" % target_line)
    for c in cs:
        if c["line"] == target_line:
            print("  id=%-6d up=%r dn=%r  lead=%s inline=%s" %
                  (c["id"], c["up"], c["down"], c["lead_markers"], c["inline_markers"]))

    print()
    print("=== 产物中 line=%d 的全部韵句记录 ===" % target_line)
    for v in vs:
        if v["line"] == target_line:
            print("  ord=%-4d cid=%-6d pos=%d %r %r" %
                  (v["ord_in_line"], v.get("couplet_id", -1),
                   v.get("couplet_pos", 0), v["text"], v["punct"]))


if __name__ == "__main__":
    main()
