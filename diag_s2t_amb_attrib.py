#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
口径归因：旧口径「19 次」与新口径「22,103 次」的差异归因

════════════════════════════════════════════════════════════════════
【要归因的问题】
════════════════════════════════════════════════════════════════════
步骤 C 验收报告写：
    s2t 歧义字（产物侧复核）：{'乾': 10, '摺': 5, '捱': 4}  共 19 次
    ⇒ 歧义面极小（占韵句字数 0.00399%）

而新口径（简体侧一对多）在《再生缘》源文上得到：
    真简体 ∩ 一对多歧义集 = 22,103 次 / 95 种

两个数字差 3 个数量级。必须查明是「统计对象不同」还是「其中一个错了」。

【假设】
旧口径 ambset = { ch : t2s(s2t(ch)) != ch }，全字表 3,562 个，
其中绝大多数是**繁体字**（繁体字 s2t 不变，但 t2s 会变 ⇒ 落选）。
统计对象是**产物（已繁体化的 verses）**。
⇒ 若产物里简体歧义字已被转成繁体，命中数理应≈「繁体侧不可逆字」出现次数，
   远小于「源文简体歧义字」次数。

关键区分：
  · 源文歧义字数（22,103）= **需要做 s2t 转换且转换有选择余地**的字数
  · 产物命中数（19）      = 转换**完成后**落在「t2s 不可逆」集合里的字数
两者不是同一事件。需要证明：产物里那 22,103 个字现在是什么形态、
以及「源文歧义字」在转换后是否都安全。

【解释器】D:/Python/Python314/python.exe
"""
import os
import re
import json
from collections import Counter, defaultdict

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
ZY_DIR = os.path.join(BASE, "work", "zy_trad_verses")
ZY_SRC = r"D:\文稿夹\新书\再生缘-陈端生.txt"
BSH_SRC = os.path.join(BASE, "work", "docx", "笔生花_精校本_第七回.txt")

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")

import opencc
CC = opencc.OpenCC("s2t")
CS = opencc.OpenCC("t2s")


def read(p):
    return open(p, encoding="utf-8", errors="ignore").read()


def build_sets():
    old = set()
    pre = defaultdict(set)
    for cp in range(0x4E00, 0x9FA6):
        t = chr(cp)
        c = CS.convert(t)
        if c != t:
            pre[c].add(t)
        if CS.convert(CC.convert(t)) != t:
            old.add(t)
    new = {c for c, ts in pre.items() if len(ts) >= 2}
    return old, new, pre


def main():
    old, new, pre = build_sets()
    print("旧口径 ambset %d 个；新口径（一对多简体）%d 个" % (len(old), len(new)))
    print("新口径中也在旧口径里的：%d 个" % len(new & old))
    print("旧口径里是繁体字（非简体）：%d 个" % len(old - new))
    print()

    for tag, src, vfile in (("《再生缘》", ZY_SRC, os.path.join(ZY_DIR, "verses.jsonl")),
                            ("《笔生花》", BSH_SRC, os.path.join(BASE, "work", "bsh_gold", "verses.jsonl"))):
        print("=" * 70)
        print(tag)
        print("=" * 70)
        raw = read(src)
        han = [c for c in raw if HAN.match(c)]
        true_simp = [c for c in han if CC.convert(c) != c]
        amb_hit = [c for c in true_simp if c in new]

        print("源文汉字 %d；真简体 %d (%.4f%%)" %
              (len(han), len(true_simp), 100.0 * len(true_simp) / len(han)))
        print("★ 源文简体侧一对多歧义命中 = %d 次 / %d 种" %
              (len(amb_hit), len(set(amb_hit))))
        print("  Top10: %s" % dict(Counter(amb_hit).most_common(10)))

        # 往返保真：转换后能否回到原简体
        bad = [c for c in set(true_simp) if CS.convert(CC.convert(c)) != c]
        print("  s2t 往返不保真字 = %d 个 %s" % (len(bad), "".join(sorted(bad))[:40]))

        # 产物侧
        if os.path.exists(vfile):
            vs = [json.loads(l) for l in open(vfile, encoding="utf-8") if l.strip()]
            prod = []
            for v in vs:
                prod.extend(v["text"])
            prod_old = [c for c in prod if c in old]
            print("  产物韵句字数 %d" % len(prod))
            print("  产物 ∩ 旧口径 = %d 次 %s" %
                  (len(prod_old), dict(Counter(prod_old).most_common(8))))
            # 源文歧义字转换后成了什么
            trans = Counter()
            for c in set(amb_hit):
                trans[CC.convert(c)] += 1
            print("  源文歧义字 s2t 后的字形（去重 %d 种）: %s" %
                  (len(trans), "".join(sorted(trans))[:80]))
            # 这些字形里，有多少本身在「一对多繁体候选」中
            risky = {t for c in set(amb_hit) for t in pre[c] if t != CC.convert(c)}
            prod_risky = [c for c in prod if c in risky]
            print("  产物中属于『其它可选繁体候选』的字 = %d 次 %s" %
                  (len(prod_risky), dict(Counter(prod_risky).most_common(8))))
        print()


if __name__ == "__main__":
    main()
