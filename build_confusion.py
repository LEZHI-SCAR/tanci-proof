"""挖掘系统性格混淆对（修正版）。

做法：取全书高频词（重复>=8），对每个词枚举"一位替换"的变体，
统计该变体在全书中的独立出现次数。若变体也高频，说明存在系统性混淆。
"""
import json, re, os
from collections import Counter, defaultdict

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
items = json.load(open(os.path.join(BASE, "parsed.json"), encoding="utf-8"))
body = [x["text"] for x in items if x["type"] == "body"]
han = lambda s: "".join(re.findall(r"[\u3400-\u9fff]", s))

lines = [han(t) for t in body]
lines = [t for t in lines if len(t) >= 4]

cnt = Counter()
for t in lines:
    for N in range(2, 6):
        for i in range(len(t) - N + 1):
            cnt[t[i:i + N]] += 1

# 高频词
hot = {g: n for g, n in cnt.items() if n >= 8 and len(g) >= 2}
print("高频词(>=8):", len(hot))

# 每个字的位置 -> 该位置上的所有候选字及词数
pos_idx = defaultdict(Counter)   # (word, pos) -> Counter(char)
for g, n in hot.items():
    for p, ch in enumerate(g):
        pos_idx[(g, p)][ch] += n

# 找出"一字之差"的对
conf = defaultdict(Counter)   # bad -> Counter(good)
for (g, p), cc in pos_idx.items():
    if len(cc) < 2:
        continue
    items_ = cc.most_common()
    base_g, base_n = items_[0]
    for ch, n in items_[1:]:
        if n >= max(3, base_n * 0.25):
            # 变体词 = g 在位置 p 替换为 ch
            var = g[:p] + ch + g[p:]
            vn = cnt.get(var, 0)
            if vn >= 3:
                conf[ch][g] += min(vn, base_n)

rows = []
for bad, goods in conf.items():
    for good, w in goods.items():
        rows.append((w, bad, good))
rows.sort(reverse=True)
print("混淆对数:", len(rows))
print()
for w, bad, good in rows[:45]:
    print(f"  {bad} → {good}   强度 {w}")

json.dump({b: dict(g) for b, g in conf.items()},
          open(os.path.join(BASE, "confusions.json"), "w", encoding="utf-8"),
          ensure_ascii=False)
print("saved")
