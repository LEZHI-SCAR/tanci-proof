"""重建异体字映射表 v3 —— 方向判定修正。

Unihan kSemanticVariant / kZVariant 实际书写方向并不统一：
    U+3400(㐀,扩展A)  kSemanticVariant  U+4E18(丘)   <- 罕见 -> 常用
    U+4E18(丘)         kSemanticVariant  U+82B2(芲)?  <- 常用 -> 罕见
    U+82B1(花)         kSemanticVariant  U+82B2(芲)   <- 常用 -> 罕见
所以不能简单取某一列，必须**按「谁是罕见字」判定**。

规则：
  A 罕见 & B 常用  ->  键 A，值 B
  A 常用 & B 罕见  ->  键 B，值 A
  A 罕见 & B 罕见  ->  取笔画少者为值
  都常见           ->  丢弃（无意义）

罕见字判定：CJK 扩展区(U+3400 及以上) 或 笔画数 >= 17
常用字判定：CJK 基本区 且 笔画数 <= 16

常见字池取全量 CJK 基本区（不依赖 Unihan 出现与否），
这样 值 一定是真正可用的常用字。
"""
import os, json, collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
U = os.path.join(BASE, "unihan")
OUT = os.path.join(BASE, "variant_map.json")

# ---------- 读笔画 ----------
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

CJK = [chr(c) for c in range(0x4E00, 0xA000)]
COMMON = {c for c in CJK if strokes.get(c, 0) <= 16}
print("笔画数据 %d  常用字池 %d" % (len(strokes), len(COMMON)))


def hx(s):
    s = s.strip()
    if s.startswith("U+"):
        s = s[2:]
    s = s.split("<")[0]
    try:
        return chr(int(s, 16))
    except Exception:
        return None


def rare(ch):
    """罕见字：扩展区 或 笔画多 或 不在常用池"""
    if ord(ch) >= 0x3400:
        return True
    if ch not in COMMON:
        return True
    return False


# ---------- 读 Unihan 变体 ----------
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

# ---------- 方向判定 ----------
cand = collections.defaultdict(set)
for a, b in pairs:
    ra, rb = rare(a), rare(b)
    if ra and not rb:
        cand[a].add(b)
    elif rb and not ra:
        cand[b].add(a)
    elif ra and rb:
        # 都罕见：取笔画少者为值
        if strokes.get(a, 99) <= strokes.get(b, 99):
            cand[a].add(b)
        else:
            cand[b].add(a)
print("候选变体:", len(cand))

# ---------- 选值：笔画最少（最常用） ----------
clean = {}
for v, bs in cand.items():
    good = [b for b in bs if b in COMMON]
    if not good:
        good = [b for b in bs if strokes.get(b, 99) <= 20]
    if not good:
        continue
    best = sorted(good, key=lambda b: (strokes.get(b, 99), b))[0]
    if best != v:
        clean[v] = best
print("建表条目:", len(clean))

# ---------- 防环（不改方向，只断环） ----------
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

# ---------- 抽查 ----------
print("\n关键抽查（生僻字应映射到常用字）:")
for v in "芲圕𬺨𠒇亻畄羙弌㢴懽憙靝悳㒷厰靝":
    print("  %s(U+%05X) -> %s" % (v, ord(v), final.get(v, "<无>")))

print("\n反向抽查（常用字不应作为键）:")
ok = True
for v in "花圖像天子德筆生正張太店楚貴妮":
    if v in final:
        print("  !! %s -> %s  (异常)" % (v, final[v]))
        ok = False
    else:
        print("  %s -> 无 (正确)" % v)

print("\n样本:", list(final.items())[:20])
json.dump(final, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print("\n已写出", OUT, len(final), "条   反向抽查通过:", ok)
