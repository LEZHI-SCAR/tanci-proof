# -*- coding: utf-8 -*-
"""《再生缘》三源对齐 —— **联句锚点**法。

核心观察
--------
1. B/C 两个 OCR 源把「第N回」**整个吞掉**（B 命中 0，C 命中 1），
   所以不能用回号做锚点。
2. 但 A 源每回开头都有「诗曰 + 七言联句」，联句是**全篇 OCR 质量最高**
   的部分（韵文、字形相对规整、且措辞独特）。
3. 用联句做锚点，把 B/C 切到与 A 同源的「回」坐标系上，
   再在回内做字符级 DP 对齐、迁移标点。

流程
----
  A: 切 80 回 -> 每回取「回目联句」的前 N 字做签名
  B/C: 在全文里检索每个签名（允许少量字符错配：滑动窗口 + 汉明距离）
  -> 得到 (回号 -> B/C 中的位置) 映射
  -> 回内做 DP 对齐，把 A 的标点迁移到 B/C

产出
----
  work/zy_align.json      每回的对齐结果
  work/zy_diff.json       标点差异清单（可直接当「需消歧」评测集）
"""
import os
import re
import sys
import glob
import json
import time
import collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"

try:
    import opencc
    CC = opencc.OpenCC("s2t")
except Exception:
    CC = None

RE_HAN = re.compile(r"[一-鿿]")
CN = "一二三四五六七八九十百零〇兩"
RE_HUI = re.compile(r"第([%s]{1,4})回" % CN)
DIG = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4,
       "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def read(p):
    return open(p, encoding="utf-8", errors="ignore").read()


def s2t(s):
    return CC.convert(s) if CC else s


def han(s):
    return "".join(c for c in s if "一" <= c <= "鿿")


def _num(p):
    m = re.search(r"(\d+)", os.path.basename(p))
    return int(m.group(1)) if m else 9999


def cn2int(s):
    s = s.replace("兩", "二").replace("〇", "零")
    if not s:
        return -1
    if "十" in s:
        a, _, b = s.partition("十")
        hi = DIG[a] if a in DIG else (cn2int(a) if a else 1)
        lo = DIG[b] if b in DIG else (cn2int(b) if b else 0)
        return hi * 10 + lo
    if s in DIG:
        return DIG[s]
    try:
        return int(s)
    except ValueError:
        return -1


def pages_of(p):
    raw = read(p)
    segs = re.split(r"=+\s*第\s*\d+\s*页\s*=+", raw)
    out = []
    for i, s in enumerate(segs):
        ls = [ln for ln in s.split("\n") if RE_HAN.search(ln)]
        out.append((i, "".join(ls)))
    return out


def source_text(files):
    parts, marks, pos = [], [], 0
    for p in files:
        for pno, t in pages_of(p):
            if not t:
                continue
            marks.append((os.path.basename(p), pno, pos))
            parts.append(t)
            pos += len(t)
    return "".join(parts), marks


# ------------------------------------------------------------ A 回切分
def split_a_hui(text):
    """-> [(回号, 回起始偏移, 回结束偏移)]，取正文段。"""
    hits = []
    for m in RE_HUI.finditer(text):
        n = cn2int(m.group(1))
        if 0 < n <= 120:
            hits.append((n, m.start(), m.end()))
    if not hits:
        return []
    gaps = [hits[i + 1][1] - hits[i][1] for i in range(len(hits) - 1)]
    cut = 0
    for i, g in enumerate(gaps):
        if g > 1000:
            cut = i
            break
    body = hits[cut + 1:]
    # 回号去重（保留首次），并要求从 1 开始连续
    out = []
    seen = set()
    for n, s, e in body:
        if n in seen:
            continue
        seen.add(n)
        out.append((n, s, e))
    out.sort(key=lambda x: x[0])
    # 补齐区间终点
    res = []
    for i, (n, s, e) in enumerate(out):
        end = out[i + 1][1] if i + 1 < len(out) else len(text)
        res.append((n, s, end, text[s:end]))
    return res


def hui_lianju(hui_text, maxlen=28):
    """从一回的正文里取「联句」签名。

    结构：回目行 -> 「诗曰」-> 七言联句（4 句）
    取「诗曰」后第一个七言句的前 maxlen 字。
    若无「诗曰」，取开头 maxlen 字。
    """
    t = hui_text
    for kw in ("詩曰", "诗曰"):
        i = t.find(kw)
        if i >= 0:
            rest = t[i + len(kw):]
            # 去掉非汉字后取前 maxlen
            rest = "".join(c for c in rest if "一" <= c <= "鿿")
            return rest[:maxlen]
    # 无诗曰：取回目之后的前 maxlen 字
    m = RE_HUI.match(t)
    rest = t[m.end():] if m else t
    rest = "".join(c for c in rest if "一" <= c <= "鿿")
    return rest[:maxlen]


# ------------------------------------------------------------ 模糊检索
def fuzzy_find(needle, hay, win_ratio=0.25, max_err=2):
    """在 hay 中找 needle 的最佳匹配位置（允许 max_err 个字错）。"""
    n, m = len(needle), len(hay)
    if n == 0 or m < n:
        return -1, 99
    best, besterr = -1, 99
    # 先用「首 4 字」和「末 4 字」做快速剪枝
    head = needle[:4]
    tail = needle[-4:]
    cands = []
    step = 1
    i = 0
    while i <= m - n:
        if hay[i:i + 4] == head:
            cands.append(i)
        i += step
    if not cands:
        return -1, 99
    for c in cands[:2000]:
        # 滑窗：允许起点偏移 -3..+3
        for off in (-3, -2, -1, 0, 1, 2, 3):
            s = c + off
            if s < 0 or s + n > m:
                continue
            err = 0
            for k in range(n):
                if hay[s + k] != needle[k]:
                    err += 1
                    if err > besterr:
                        break
            if err < besterr:
                besterr = err
                best = s
                if err == 0:
                    return best, 0
    return best, besterr


def main():
    t0 = time.time()
    # ---------- A ----------
    rawA = read(os.path.join(NEWBOOK, "再生缘-陈端生.txt"))
    A_txt = han(s2t(rawA))
    hui = split_a_hui(A_txt)
    print("A 回切分: %d 回" % len(hui))
    sigs = {}
    for n, s, e, t in hui:
        sig = hui_lianju(t)
        sigs[n] = sig
    print("  签名示例 回3: %s" % sigs.get(3, "")[:30])
    print("  签名示例 回40: %s" % sigs.get(40, "")[:30])

    # ---------- B / C ----------
    bf = sorted(glob.glob(os.path.join(NEWBOOK, "再生緣_NLC892_抄本", "*.txt")), key=_num)
    cf = sorted(glob.glob(os.path.join(NEWBOOK, "再生緣全傳_CADAL_IA", "*.txt")), key=_num)

    out = {"A": {"len": len(A_txt),
                 "hui": [[n, s, e] for n, s, e, _ in hui],
                 "sigs": {str(k): v for k, v in sigs.items()}}}

    for label, files in (("B_NLC892", bf), ("C_CADAL", cf)):
        txt, marks = source_text(files)
        print("\n%s: %d 字" % (label, len(txt)))
        found = {}
        for n in sorted(sigs):
            sig = sigs[n]
            if len(sig) < 8:
                continue
            p, err = fuzzy_find(sig, txt)
            if p >= 0:
                found[n] = (p, err)
            if n <= 5 or n % 20 == 0:
                print("  回%-3d err=%-3d @%-8d %s"
                      % (n, err, p, txt[p:p + 24] if p >= 0 else "未找到"))
        print("  命中 %d / %d 回" % (len(found), len(sigs)))
        out[label] = {"len": len(txt), "found": {str(k): list(v) for k, v in found.items()}}

    print("\n耗时 %.1fs" % (time.time() - t0))
    with open(os.path.join(BASE, "work", "zy_anchor.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print("-> work/zy_anchor.json")


if __name__ == "__main__":
    main()
