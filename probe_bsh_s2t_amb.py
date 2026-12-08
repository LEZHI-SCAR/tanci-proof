#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
s2t 歧义口径探针（步骤 D 修正用）

════════════════════════════════════════════════════════════════════
【为什么需要这个探针】
════════════════════════════════════════════════════════════════════
build_bsh_gold.py 第一次跑出的「s2t 歧义字 312 种 / 760 次」与先前实测
「简体侧 s2t 一对多歧义字 = 0」矛盾。

根因：原口径写的是
    ambset = { ch : t2s(s2t(ch)) != ch }        # 全字表遍历
再统计 verses 里命中 ambset 的字。

这个口径**把已是繁体、但 t2s 后不等于自身的字也算进去了**：
    「後」→ s2t 仍是「後」，但 t2s(後) = 「后」 ≠ 「後」 ⇒ 後 被误判为「歧义字」
这类字根本不经过 s2t 转换（它是繁体原文），对「简体转繁体」毫无风险。
所以 312 种 / 760 次是**伪歧义**。

════════════════════════════════════════════════════════════════════
【正确口径：一对多歧义 = 简体字 c 有 ≥2 个繁体前身】
════════════════════════════════════════════════════════════════════
定义：T(c) = { t : t2s(t) = c }     （繁体集合）
若 |T(c)| ≥ 2 ⇒ c 的繁体写法不唯一 ⇒ s2t(c) 有歧义（多义字形，
如「发」→{發,髮}、「后」→{后,後}、「里」→{里,裏,裡}）。

此口径只对**简体字 c** 有意义：繁体字本身不需要被 s2t 转换。

三个指标：
  ① 全字表歧义面       = |{c : |T(c)| ≥ 2}| / 全简体字表
  ② 本书源文命中       = 源文中「真简体字」∩ 歧义集 的字数
  ③ s2t 往返保真       = t2s(s2t(c)) == c 是否对本书所有真简体字成立
                            （不成立 ⇒ s2t 转换会把字改错，是真风险）

【解释器】D:/Python/Python314/python.exe
"""
import os
import re
from collections import Counter, defaultdict

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
SRC = os.path.join(BASE, "work", "docx", "笔生花_精校本_第七回.txt")
ZY = r"D:\文稿夹\新书\再生缘-陈端生.txt"

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")

import opencc
CC = opencc.OpenCC("s2t")
CS = opencc.OpenCC("t2s")


def build_reverse():
    """t2s 反向表：繁体 t -> 简体 c；并统计每个 c 的繁体前身集合。"""
    pre = defaultdict(set)
    for cp in range(0x4E00, 0x9FA6):
        t = chr(cp)
        c = CS.convert(t)
        if c != t:                       # t 是「繁体侧」字，其简体化结果为 c
            pre[c].add(t)
    return pre


def main():
    pre = build_reverse()

    # ── ① 全字表歧义面 ──
    amb = {c: pre[c] for c in pre if len(pre[c]) >= 2}
    print("【① 全字表歧义面】")
    print("  繁体→简体 反向表覆盖简体字 %d 个" % len(pre))
    print("  一对多歧义简体字 %d 个" % len(amb))
    total_s = sum(len(v) for v in pre.values())
    print("  歧义面 = %d / %d = %.2f%%" % (len(amb), total_s, 100.0 * len(amb) / max(1, total_s)))
    top = sorted(amb.items(), key=lambda kv: -len(kv[1]))[:12]
    print("  歧义最甚 Top12（简体 → 繁体候选）:")
    for c, ts in top:
        print("    %s → %s" % (c, "".join(sorted(ts))))

    # ── ② 源文命中 ──
    print()
    print("【② 本书（笔生花）源文命中】")
    raw = open(SRC, encoding="utf-8", errors="ignore").read()
    han = [c for c in raw if HAN.match(c)]
    # 真简体字：s2t(c) != c（即该字经过 s2t 会变化 ⇒ 它是简体字形）
    true_simp = [c for c in han if CC.convert(c) != c]
    resid_true = [c for c in han if c in amb]
    print("  源文汉字 %d" % len(han))
    print("  真简体字（s2t(c)!=c） %d = %.2f%%" % (len(true_simp), 100.0 * len(true_simp) / len(han)))
    print("  简体同形字（s2t(c)==c，无法区分） %d = %.2f%%" % (len(han) - len(true_simp),
                                                            100.0 * (len(han) - len(true_simp)) / len(han)))
    print("  ★ 真简体字 ∩ 一对多歧义集 = %d 次 / %d 种" % (len(resid_true), len(set(resid_true))))
    if resid_true:
        print("    ", dict(Counter(resid_true).most_common(20)))

    # ── ③ s2t 往返保真 ──
    print()
    print("【③ s2t 往返保真（对本书所有真简体字）】")
    bad = [c for c in set(true_simp) if CS.convert(CC.convert(c)) != c]
    print("  真简体字去重 %d 个" % len(set(true_simp)))
    print("  t2s(s2t(c)) != c 的字 = %d 个 %s" % (len(bad), "".join(sorted(bad))[:60]))
    print("  ⇒ %s" % ("s2t 对本书**无损**（转换后仍能回到原简体字）" if not bad
                        else "存在不可逆字，需人工确认"))

    # ── ④ 已有繁体侧是否被误判 ──
    print()
    print("【④ 旧口径为何虚报：已在繁体侧的字】")
    old = set()
    for cp in range(0x4E00, 0x9FA6):
        ch = chr(cp)
        if CS.convert(CC.convert(ch)) != ch:
            old.add(ch)
    fake = old - set(CC.convert(c) for c in han) - set(han)
    print("  旧口径 ambset 规模 %d" % len(old))
    print("  其中**本书根本未出现**的字 %d 个" % len(fake))
    print("  旧口径命中本书韵句 760 次中，真简体字占 %d 次" %
          sum(1 for c in han if c in amb))

    # ── 对照：《再生缘》 ──
    if os.path.exists(ZY):
        print()
        print("【⑤ 对照：《再生缘》同一口径】")
        raw2 = open(ZY, encoding="utf-8", errors="ignore").read()
        han2 = [c for c in raw2 if HAN.match(c)]
        ts2 = [c for c in han2 if CC.convert(c) != c]
        hit2 = [c for c in ts2 if c in amb]
        bad2 = [c for c in set(ts2) if CS.convert(CC.convert(c)) != c]
        print("  汉字 %d / 真简体 %d (%.4f%%)" % (len(han2), len(ts2), 100.0 * len(ts2) / len(han2)))
        print("  真简体 ∩ 歧义集 = %d 次 / %d 种 %s" %
              (len(hit2), len(set(hit2)), dict(Counter(hit2).most_common(10))))
        print("  往返不保真字 = %d 个 %s" % (len(bad2), "".join(sorted(bad2))[:60]))


if __name__ == "__main__":
    main()
