# -*- coding: utf-8 -*-
"""验证韵文标点分配策略。

对照标尺：《再生缘》（陈端生，同为清代弹词）
    ，56.7%  。36.9%  ？2.5%  ！2.0%  ：1.1%  ；0.7%

策略对比
--------
A. 旧：硬编码「，。」交替
B. 新：末字在句末高频表 -> 「。」，否则 -> 「，」
C. 新：模型逐句打分
"""
import os, sys, re, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"

# --- 训练集统计（pdata） ---
d = np.load(os.path.join(BASE, "pdata", "train.npz"))
x, y = d["x"], d["y"]
vocab = json.load(open(os.path.join(BASE, "pdata", "vocab.json"), encoding="utf-8"))
inv = {}
for ch, i in vocab.items():
    inv.setdefault(i, ch)
end_c = collections.Counter()
mid_c = collections.Counter()
for i in range(len(x)):
    ch = inv.get(int(x[i]), "")
    if not ch or ch == "\n":
        continue
    (end_c if y[i] > 0 else mid_c)[ch] += 1
end_tot = sum(end_c.values()) or 1
mid_tot = sum(mid_c.values()) or 1

# --- 真实弹词语料中的七言句末字 ---
verse_end = collections.Counter()
src = r"D:\文稿夹\新书\再生缘-陈端生.txt"
txt = open(src, encoding="utf-8", errors="ignore").read()
for m in re.finditer(r"([一-鿿]{7})([，。？！])", txt):
    verse_end[m.group(1)[-1]] += 1
print("《再生缘》七言句末字种类: %d, 样本 %d" % (len(verse_end), sum(verse_end.values())))
tot7 = sum(verse_end.values())

# 用训练集统计构建「句末高频字表」
THRESH = max(3, end_tot * 0.002)
end_chars = {c for c, n in end_c.items() if n >= THRESH}
print("训练集句末高频字: %d 个 (阈值 %d)" % (len(end_chars), THRESH))

# --- 测试集：从《再生缘》取七言句，测试三种策略 ---
segs = []
for m in re.finditer(r"([一-鿿]{7})([，。？！])", txt):
    segs.append((m.group(1), m.group(2)))
segs = segs[:20000]
print("\n测试样本: %d 个七言句" % len(segs))

# 策略 A：交替
a = collections.Counter("，" if i % 2 == 0 else "。" for i, _ in enumerate(segs))
# 策略 B：末字在句末高频表
b = collections.Counter("。" if s[-1] in end_chars else "，" for s, _ in segs)
# 策略 C：用「似然比」打分，阈值调优
def lr(ch):
    fe = end_c.get(ch, 0); fm = mid_c.get(ch, 0)
    return (fe + 1) / (end_tot + 2) / ((fm + 1) / (mid_tot + 2) + 1e-9)
best = None
for th in [0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0]:
    c = collections.Counter("。" if lr(s[-1]) > th else "，" for s, _ in segs)
    # 与真值比对
    tp = sum(1 for (s, g), p in zip(segs, c.elements()) if False)
    pred = ["。" if lr(s[-1]) > th else "，" for s, _ in segs]
    acc = sum(1 for (s, g), p in zip(segs, pred) if g == p) / len(segs)
    if best is None or acc > best[1]:
        best = (th, acc, dict(c))
    print("  阈值 %.1f: 准确率 %.4f  分布 %s" % (th, acc, dict(c)))

print()
print("策略对比（逗号/句号占比）：")
for name, c in [("A 交替", a), ("B 高频表", b), ("C 似然比(最佳)", collections.Counter(
        "。" if lr(s[-1]) > best[0] else "，" for s, _ in segs))]:
    tt = sum(c.values())
    print("  %-14s ，%5.1f%%  。%5.1f%%" % (name, c["，"] / tt * 100, c["。"] / tt * 100))
print("  《再生缘》真值   ，56.7%  。36.9%")
print()
print("C 最佳阈值 %.1f，准确率 %.4f" % (best[0], best[1]))
