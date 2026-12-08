"""构建繁体常用字池 + 重建异体字映射（v4）。

核心改进：
  1. 用 576 万字明清校本命本语料的实际用字（corpus_chars.json）作常用字基准
     —— 语料高频字 = 该书真正该用的字，绝不能被异体映射替换掉
  2. 语料是简体排印本 -> 用 opencc s2t 转成繁体，构成「繁体常用字池」
  3. 异体映射：键 = 生僻/罕见字，值 = 繁体常用字池内的字
     硬护栏：语料高频字（转繁后）不得出现在键中
"""
import os, json, collections
from opencc import OpenCC

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
U = os.path.join(BASE, "unihan")
OUT = os.path.join(BASE, "variant_map.json")

cc_s2t = OpenCC("s2t")
cc_s2tw = OpenCC("s2t")   # 用同一套做统一转换

# ---------- 1. 语料常用字 -> 繁体常用字池 ----------
cc = json.load(open(os.path.join(BASE, "corpus_chars.json"), encoding="utf-8"))
freq = cc["freq"]
print("语料字种:", len(freq))

# 语料高频字（转繁后）—— 这些是"绝对不能被替换"的字
high_freq = set()
for ch, n in freq.items():
    if n >= 10:
        high_freq.add(ch)
print("语料高频字(简):", len(high_freq))

# 全部语料用字转繁 -> 繁体常用池
pool_t = set()
for ch in freq:
    try:
        for c in cc_s2t.convert(ch):
            pool_t.add(c)
    except Exception:
        pass
print("繁体常用字池:", len(pool_t))

# 高频字转繁 -> 保护集
protect = set()
for ch in high_freq:
    for c in cc_s2t.convert(ch):
        protect.add(c)
print("保护集(不得作为键):", len(protect))

# ---------- 2. 笔画 ----------
strokes = {}
with open(os.path.join(U, "Unihan_IRGSources.txt"), encoding="utf-8") as f:
    for line in f:
        if line.startswith("#") or "\t" not in line:
            continue
        p = line.rstrip("\n").split("\t")
        if len(p) < 3:
            continue
        try:
            ch = chr(int(p[0][2:], 16))
        except ValueError:
            continue
        if p[1] == "kTotalStrokes":
            try:
                strokes[ch] = int(p[2].split()[0])
            except ValueError:
                pass


def hx(s):
    s = s.strip()
    if s.startswith("U+"):
        s = s[2:]
    s = s.split("<")[0]
    try:
        return chr(int(s, 16))
    except Exception:
        return None


def is_ext(ch):
    return ord(ch) >= 0x3400


# ---------- 3. 读 Unihan 变体对 ----------
pairs = []
with open(os.path.join(U, "Unihan_Variants.txt"), encoding="utf-8") as f:
    for line in f:
        if line.startswith("#") or "\t" not in line:
            continue
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 3:
            continue
        try:
            a = chr(int(parts[0][2:], 16))
        except ValueError:
            continue
        if parts[1] not in ("kSemanticVariant", "kZVariant"):
            continue
        b = hx(parts[2])
        if b is None or b == a:
            continue
        pairs.append((a, b))
print("Unihan 变体对:", len(pairs))

# ---------- 4. 方向判定 ----------
# 「罕见」= 扩展区 或 不在高频保护集（语料里频次 < 10 的字，视为罕用/生僻）
# 「常用」= 在高频保护集内
def rare(ch):
    return is_ext(ch) or ch not in protect


cand = collections.defaultdict(set)
for a, b in pairs:
    ra, rb = rare(a), rare(b)
    if ra and not rb:
        cand[a].add(b)          # 罕见 -> 常用
    elif rb and not ra:
        cand[b].add(a)          # 常用 -> 罕见，反向取
    # 都罕见 / 都常用 -> 丢弃

print("候选罕见字:", len(cand))

# ---------- 5. 建表 ----------
clean = {}
for v, bs in cand.items():
    # 键不能是保护字（语料高频字）
    if v in protect:
        continue
    # 值必须在繁体常用池内
    good = [b for b in bs if b in pool_t]
    if not good:
        continue
    best = sorted(good, key=lambda b: (strokes.get(b, 99), b))[0]
    if best != v:
        clean[v] = best
print("建表条目:", len(clean))

# ---------- 6. 防环 ----------
def resolve(ch, seen=None):
    if seen is None:
        seen = set()
    if ch in seen:
        return ch
    seen.add(ch)
    t = clean.get(ch)
    if t is None or t == ch:
        return ch
    return resolve(t, seen)

final = {}
for v in list(clean):
    r = resolve(v)
    if r != v and r in pool_t:
        final[v] = r
print("防环后:", len(final))

# ---------- 7. 抽查 ----------
print("\n[生僻字 -> 常用字]")
for v in "芲圕𬺨𠒇亻畄羙弌㢴懽憙靝悳㒷厰㣺覌":
    print("  %s(U+%05X) -> %s" % (v, ord(v), final.get(v, "<无>")))

print("\n[保护字抽查：以下不应作为键]")
bad = []
for v in "花圖像天子德筆生正張太店楚貴妮兒兩個人":
    if v in final:
        bad.append((v, final[v]))
print("  异常:", bad if bad else "无 (全部通过)")

print("\n[值必须是繁体常用字]")
bad2 = [(k, v) for k, v in final.items() if v not in pool_t]
print("  异常:", bad2[:10] if bad2 else "无 (全部通过)")

print("\n样本:", list(final.items())[:25])
json.dump(final, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print("\n已写出", OUT, len(final), "条")
