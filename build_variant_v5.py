"""重建异体字映射表 v5（最终版）。

教训记录：
  Unihan kSemanticVariant / kZVariant 的书写方向不统一：
      U+3400(㐀) kSemanticVariant U+4E18(丘)   罕见 -> 常用
      U+82B1(花) kSemanticVariant U+82B2(芲)   常用 -> 罕见
  旧脚本一律取「第二列 -> 第一列」，把 花 变成 芲、圖 变成 圕，方向完全反了。

判定罕见/常用的可靠依据（不依赖 Unihan 方向）：
  罕见字 = CJK 扩展区(U+3400+)  或  笔画数 >= 13  或  语料频次 < 10
  常用字 = 反之

值的选择优先级：语料频次高 > 笔画少
键的保护：语料频次 >= 10 的字绝不能作为键（否则常用字被误替换）
"""
import os, json, collections
from opencc import OpenCC

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
U = os.path.join(BASE, "unihan")
OUT = os.path.join(BASE, "variant_map.json")
cc = OpenCC("s2t")

# ---------- 1. 语料频次（含繁体形态） ----------
raw = json.load(open(os.path.join(BASE, "corpus_chars.json"), encoding="utf-8"))["freq"]
freq = collections.Counter()
for ch, n in raw.items():
    freq[ch] += n
    for c in cc.convert(ch):          # 繁体形态也记一次
        freq[c] += n
print("语料字种(简+繁):", len(freq))

# 高频保护集：语料常用字（简繁两形态）
protect = {ch for ch, n in freq.items() if n >= 10}
print("保护集:", len(protect))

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
    """CJK 扩展区(生僻字)判定。

    基本区 U+4E00-U+9FFF 是常用字区；扩展A U+3400-U+4DBF、扩展B U+20000+ 才是生僻区。
    """
    o = ord(ch)
    return 0x3400 <= o <= 0x4DBF or o >= 0x20000


def rare(ch):
    """罕见字判定"""
    if is_ext(ch):
        return True
    if ch in protect:
        return False
    st = strokes.get(ch)
    if st is None:
        return True          # 无笔画数据 -> 视为罕见
    return st >= 13 or freq.get(ch, 0) < 10


# ---------- 3. 读变体对 ----------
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
print("变体对:", len(pairs))

# ---------- 4. 方向判定 ----------
cand = collections.defaultdict(set)
for a, b in pairs:
    ra, rb = rare(a), rare(b)
    if ra and not rb:
        cand[a].add(b)                 # 罕见 -> 常用
    elif rb and not ra:
        cand[b].add(a)                 # 常用 -> 罕见，取反
    elif ra and rb:
        # 两端都罕见：取笔画少者作值
        if strokes.get(a, 99) <= strokes.get(b, 99):
            cand[a].add(b)
        else:
            cand[b].add(a)
print("候选罕见字:", len(cand))

# ---------- 5. 建表 ----------
clean = {}
for v, bs in cand.items():
    if v in protect:                   # 硬护栏：常用字不得作键
        continue
    # 值优先取语料频次高者，其次笔画少者
    best = sorted(bs, key=lambda b: (-freq.get(b, 0), strokes.get(b, 99), b))[0]
    if best != v and not rare(best):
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
    if r != v:
        final[v] = r
print("防环后:", len(final))

# ---------- 7. 抽查 ----------
print("\n[生僻字 -> 常用字]")
for v in "芲圕𬺨𠒇畄羙弌㢴懽憙靝悳㒷厰㣺覌":
    print("  %s(U+%05X) -> %s" % (v, ord(v), final.get(v, "<无>")))

print("\n[保护字抽查：常用字不应作为键]")
bad = [(v, final[v]) for v in "花圖像天子德筆生正張太店楚貴妮兒兩個人歡喜" if v in final]
print("  异常:", bad if bad else "无 (全部通过)")

print("\n[值必须是常用字]")
bad2 = [(k, v) for k, v in final.items() if rare(v)]
print("  异常:", bad2[:10] if bad2 else "无 (全部通过)")

print("\n样本:", list(final.items())[:20])
json.dump(final, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print("\n已写出", OUT, len(final), "条")
