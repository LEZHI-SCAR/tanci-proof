"""构建形近字候选表与异体字映射表。

数据源：Unicode Unihan (kFourCornerCode / kTotalStrokes / kRSUnicode / kSemanticVariant)
输出：
  shape_cands.json  -- 字 -> 形近候选字列表（按相似度排序）
  variant_map.json  -- 异体字 -> 正字
"""
import json, os, re, unicodedata
from collections import defaultdict

U = r"D:\Program Files\WorkBuddy\bshtmp\unihan"
OUT = r"D:\Program Files\WorkBuddy\bshtmp"

four = {}      # char -> 四角号码
strokes = {}   # char -> 总笔画
radical = {}   # char -> (部首, 部首笔画)
sem = {}       # char -> 语义变体
zvar = {}      # char -> 区域变体

for line in open(os.path.join(U, "Unihan_DictionaryLikeData.txt"), encoding="utf-8"):
    if line.startswith("#") or not line.strip():
        continue
    parts = line.rstrip("\n").split("\t")
    if len(parts) < 3:
        continue
    cp, field, val = parts[0], parts[1], parts[2]
    if not cp.startswith("U+"):
        continue
    try:
        ch = chr(int(cp[2:], 16))
    except ValueError:
        continue
    if field == "kFourCornerCode":
        four[ch] = val.split()[0][:4]

for line in open(os.path.join(U, "Unihan_IRGSources.txt"), encoding="utf-8"):
    if line.startswith("#") or not line.strip():
        continue
    parts = line.rstrip("\n").split("\t")
    if len(parts) < 3:
        continue
    cp, field, val = parts[0], parts[1], parts[2]
    try:
        ch = chr(int(cp[2:], 16))
    except ValueError:
        continue
    if field == "kRSUnicode":
        try:
            r, s = val.split(".")
            radical[ch] = (int(r), int(s))
        except ValueError:
            pass
    elif field == "kTotalStrokes":
        try:
            strokes[ch] = int(val.split()[0])
        except ValueError:
            pass

for line in open(os.path.join(U, "Unihan_Variants.txt"), encoding="utf-8"):
    if line.startswith("#") or not line.strip():
        continue
    parts = line.rstrip("\n").split("\t")
    if len(parts) < 3:
        continue
    cp, field, val = parts[0], parts[1], parts[2]
    try:
        ch = chr(int(cp[2:], 16))
    except ValueError:
        continue
    if field == "kSemanticVariant":
        sem.setdefault(ch, []).append(val.split()[0])
    elif field == "kZVariant":
        zvar.setdefault(ch, []).append(val.split()[0])

print("fourcorner:", len(four), "strokes:", len(strokes), "radical:", len(radical),
      "semantic:", len(sem), "zvariant:", len(zvar))

def hexchar(s):
    """把 'U+4E18' 或 '4E18' 解析为字符。"""
    s = s.strip()
    if s.startswith("U+"):
        s = s[2:]
    # 去掉 <kXxx> 后缀
    s = s.split("<")[0]
    try:
        return chr(int(s, 16))
    except Exception:
        return None

# ---------- 形近候选 ----------
# 规则：四角码前2位相同 + 笔画差<=2 + 部首相同 或 部首笔画相近
buckets = defaultdict(list)
for ch, code in four.items():
    st = strokes.get(ch)
    rd = radical.get(ch)
    if st is None or rd is None:
        continue
    buckets[code[:2]].append((ch, st, rd))

shape = {}
for code2, items in buckets.items():
    for i, (ch, st, rd) in enumerate(items):
        cands = []
        for ch2, st2, rd2 in items:
            if ch2 == ch:
                continue
            ds = abs(st2 - st)
            dr = abs(rd2[0] - rd[0])
            same_rad = (rd2[0] == rd[0])
            if ds > 3:
                continue
            # 评分：同部首最佳
            if same_rad:
                sc = 100 - ds * 10 - dr
            elif dr <= 2:
                sc = 60 - ds * 8 - dr * 5
            else:
                sc = 30 - ds * 5 - dr * 3
            if sc <= 0:
                continue
            cands.append((sc, ch2))
        if cands:
            cands.sort(reverse=True)
            shape[ch] = [c for _, c in cands[:24]]

json.dump(shape, open(os.path.join(OUT, "shape_cands.json"), "w", encoding="utf-8"),
          ensure_ascii=False)
print("shape_cands:", len(shape), "avg cands:",
      round(sum(len(v) for v in shape.values()) / max(1, len(shape)), 1))

# ---------- 异体字映射 ----------
vm = {}
for src, targets in sem.items():
    for t in targets:
        c = hexchar(t)
        if c and c != src:
            vm[src] = c
            break
for src, targets in zvar.items():
    if src in vm:
        continue
    for t in targets:
        c = hexchar(t)
        if c and c != src:
            vm[src] = c
            break

json.dump(vm, open(os.path.join(OUT, "variant_map.json"), "w", encoding="utf-8"),
          ensure_ascii=False)
print("variant_map:", len(vm))
print("samples:", {k: vm[k] for k in list(vm)[:15]})
