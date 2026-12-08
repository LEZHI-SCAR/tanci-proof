"""构建宽召回的错字候选表 + 训练字符级 n-gram 语言模型。

候选来源（并联，宽召回）：
  A. 四角号码：前2位或后2位相同（字形轮廓相近）
  B. 笔画数相近（±2）
  C. 部首相同或部首笔画相近
  D. 同音（pypinyin，忽略声调）
  E. 异体字/区域变体（正反两个方向）

输出：
  cand_wide.json   字 -> 候选列表（含来源标记）
  char_freq.json   字 -> 在语料中的出现次数
  ngram.json       字符 n-gram 计数（用于 LM 打分）
"""
import json, os, re, sys, math
from collections import defaultdict, Counter

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
U = os.path.join(BASE, "unihan")

# ---------------- 载入 Unihan ----------------
four, strokes, radical = {}, {}, {}
for line in open(os.path.join(U, "Unihan_DictionaryLikeData.txt"), encoding="utf-8"):
    if line.startswith("#"):
        continue
    p = line.rstrip("\n").split("\t")
    if len(p) < 3 or not p[0].startswith("U+"):
        continue
    try:
        ch = chr(int(p[0][2:], 16))
    except ValueError:
        continue
    if p[1] == "kFourCornerCode":
        four[ch] = p[2].split()[0][:4]

for line in open(os.path.join(U, "Unihan_IRGSources.txt"), encoding="utf-8"):
    if line.startswith("#"):
        continue
    p = line.rstrip("\n").split("\t")
    if len(p) < 3 or not p[0].startswith("U+"):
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
    elif p[1] == "kRSUnicode":
        try:
            r, s = p[2].split(".")
            radical[ch] = (int(r), int(s))
        except ValueError:
            pass

print("unihan: four=%d strokes=%d radical=%d" % (len(four), len(strokes), len(radical)))

# ---------------- 语料 ----------------
def load_corpus():
    texts = []
    # 再生缘：同体裁、同代弹词，最贴近的语料
    p = r"D:\文稿夹\新书\再生缘-陈端生.txt"
    if os.path.exists(p):
        texts.append(open(p, encoding="utf-8").read())
    # 红楼梦（繁体）
    d = os.path.join(BASE, "corpus", "hlm2")
    if os.path.isdir(d):
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".txt"):
                texts.append(open(os.path.join(d, fn), encoding="utf-8").read())
    return texts

texts = load_corpus()
print("corpus docs:", len(texts))

HAN = re.compile(r"[\u3400-\u9fff]")
from opencc import OpenCC
_cc = OpenCC("t2s")

corpus_chars = []
for t in texts:
    corpus_chars.append("".join(HAN.findall(_cc.convert(t))))
full_corpus = "".join(corpus_chars)
print("corpus han chars (simplified space): %d" % len(full_corpus))

# 只保留语料中出现过的字（字表 = 合法汉字集）
char_freq = Counter(full_corpus)
vocab = {c for c, n in char_freq.items() if n >= 3}
print("vocab (freq>=3):", len(vocab))

# ---------------- 同音表 ----------------
from pypinyin import lazy_pinyin, Style
py_map = defaultdict(set)
uniq = sorted(vocab)
for i in range(0, len(uniq), 800):
    chunk = uniq[i:i+800]
    for ch, py in zip(chunk, lazy_pinyin(chunk, style=Style.NORMAL, errors=lambda x: None)):
        if py:
            py_map[py].add(ch)
# 声母韵母（去声调）
from pypinyin import pinyin, Style as S2
initials = defaultdict(set)
for i in range(0, len(uniq), 800):
    chunk = uniq[i:i+800]
    for ch, py in zip(chunk, lazy_pinyin(chunk, style=Style.NORMAL, errors=lambda x: None)):
        if py:
            initials[py[0]].add(ch)
print("pinyin keys:", len(py_map))

json.dump({k: list(v) for k, v in py_map.items()},
          open(os.path.join(BASE, "pinyin_map.json"), "w", encoding="utf-8"),
          ensure_ascii=False)

# ---------------- 候选生成 ----------------
# 索引：四角前2位 / 四角后2位 / 部首 / 笔画桶
idx_fc2 = defaultdict(set); idx_bc2 = defaultdict(set)
idx_rad = defaultdict(set); idx_stroke = defaultdict(set)
for ch in vocab:
    fc = four.get(ch)
    if fc and len(fc) == 4:
        idx_fc2[fc[:2]].add(ch)
        idx_bc2[fc[2:]].add(ch)
    rd = radical.get(ch)
    if rd:
        idx_rad[rd[0]].add(ch)
    st = strokes.get(ch)
    if st:
        for d in (-2, -1, 0, 1, 2):
            idx_stroke[st + d].add(ch)

def hx(s):
    s = s.strip()
    if s.startswith("U+"):
        s = s[2:]
    s = s.split("<")[0]
    try:
        return chr(int(s, 16))
    except Exception:
        return None

variant_map = json.load(open(os.path.join(BASE, "variant_map.json"), encoding="utf-8"))
var_rev = defaultdict(set)
for a, b in variant_map.items():
    var_rev[b].add(a)

cand_wide = {}
MAXSRC = 60      # 每来源最多保留候选数
for ch in vocab:
    fc = four.get(ch); st = strokes.get(ch); rd = radical.get(ch)
    cands = {}
    def add(c, src):
        if c != ch and c in vocab:
            cands.setdefault(c, set()).add(src)
    if fc and len(fc) == 4:
        for c in list(idx_fc2.get(fc[:2], ()))[:MAXSRC]: add(c, "fc2")
        for c in list(idx_bc2.get(fc[2:], ()))[:MAXSRC]: add(c, "bc2")
    if st:
        for c in list(idx_stroke.get(st, ()))[:MAXSRC]: add(c, "st")
    if rd:
        for c in list(idx_rad.get(rd[0], ()))[:MAXSRC]: add(c, "rad")
    for c in var_rev.get(ch, ()): add(c, "var")
    # 同音
    for c in list(py_map.get("".join(lazy_pinyin([ch], errors=lambda x: None)), ()))[:MAXSRC]: add(c, "py")
    if cands:
        cand_wide[ch] = {c: sorted(s) for c, s in cands.items()}

# 压缩为 {ch: [[cand, "srcs"], ...]}
compact = {ch: [[c, "".join(s)] for c, s in v.items()] for ch, v in cand_wide.items()}
json.dump(compact, open(os.path.join(BASE, "cand_wide.json"), "w", encoding="utf-8"),
          ensure_ascii=False)
avg = sum(len(v) for v in compact.values()) / max(1, len(compact))
print("cand_wide chars: %d, avg cands: %.1f" % (len(compact), avg))

# ---------------- n-gram ----------------
N = 3
ngrams = Counter()
for t in corpus_chars:
    for i in range(len(t) - N + 1):
        ngrams[t[i:i+N]] += 1
print("ngram entries:", len(ngrams))

json.dump(char_freq, open(os.path.join(BASE, "char_freq.json"), "w", encoding="utf-8"),
          ensure_ascii=False)
# n-gram 只存 count>=1 的，存成 dict
json.dump(ngrams, open(os.path.join(BASE, "ngram3.json"), "w", encoding="utf-8"),
          ensure_ascii=False)
print("saved cand_wide.json / char_freq.json / ngram3.json")
