# -*- coding: utf-8 -*-
"""《再生缘》三源**回目级**对齐 v2。

修正 v1 的两个错误：
  1. find_hui 用 `seen` 字典去重，把 A 的「目录 + 正文」两次命中压成 1 个 ->
     必须**保留全部命中**，再按「回号单调递增」切出正文段
  2. B/C 源 OCR 把「第N回」整个吞掉或讹成怪字 -> 纯正则抓不到
     -> 改用**回目联句**做锚点：正文的回目后紧跟「诗曰」+ 七言联句，
        联句是 OCR 质量最高、且两源措辞一致的部分

三源结构：
  A 再生缘-陈端生.txt   80 回，正文回目 = 「第一回　东斗君云霄被谪」
  B NLC892抄本          词系本，无回目行，但正文逐字同 A
  C CADAL全傳          有回目行（OCR 讹误）
"""
import os
import re
import sys
import glob
import json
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
    """汉字数字 -> int。支持 一..九十九 / 一百 / 零 / 〇 / 兩(=二)。"""
    s = s.replace("兩", "二").replace("〇", "零")
    if not s:
        return -1
    DIG = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4,
           "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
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


def all_hui(text):
    """保留全部「第N回」命中。"""
    out = []
    for m in RE_HUI.finditer(text):
        n = cn2int(m.group(1))
        if 0 < n <= 120:
            out.append((n, m.start(), m.end()))
    return out


def split_toc_body(hits):
    """把命中切成「目录段」与「正文段」。

    A 源结构：目录段回号 1..80 连续排布（间距 ~13 字），
               正文段回号 1..80 但间距 ~7000 字。
    判据：**第一个间距 > 1000 的位置**即为目录->正文的跳变点。
    （目录间隔恒定 ~13，正文间隔 ~7000，量级差 500 倍，阈值 1000 足够安全）
    """
    if not hits:
        return [], []
    gaps = [hits[i + 1][1] - hits[i][1] for i in range(len(hits) - 1)]
    cut = 0
    for i, g in enumerate(gaps):
        if g > 1000:
            cut = i
            break
    toc = hits[:cut + 1]
    body = hits[cut + 1:]
    return toc, body


def main():
    # ---------------- A ----------------
    rawA = read(os.path.join(NEWBOOK, "再生缘-陈端生.txt"))
    A_txt = han(s2t(rawA))
    ah = all_hui(A_txt)
    toc, body = split_toc_body(ah)
    print("A 命中 %d -> 目录段 %d, 正文段 %d" % (len(ah), len(toc), len(body)))
    print("  正文段回号: %s" % (",".join(str(h[0]) for h in body[:10])) + " ... " +
          (",".join(str(h[0]) for h in body[-5:]) if body else ""))
    for h in body[:3]:
        print("    回%-3d @%-8d %s" % (h[0], h[1], A_txt[h[1]:h[1] + 22]))

    # ---------------- B / C ----------------
    bf = sorted(glob.glob(os.path.join(NEWBOOK, "再生緣_NLC892_抄本", "*.txt")), key=_num)
    cf = sorted(glob.glob(os.path.join(NEWBOOK, "再生緣全傳_CADAL_IA", "*.txt")), key=_num)

    res = {"A": {"len": len(A_txt), "body": body, "toc": toc}}
    for label, files in (("B_NLC892", bf), ("C_CADAL", cf)):
        txt, marks = source_text(files)
        hits = all_hui(txt)
        print("\n%s: %d 字，'第N回' 命中 %d" % (label, len(txt), len(hits)))
        for h in hits[:5]:
            print("    @%-8d n=%-3d %s" % (h[1], h[0], txt[h[1]:h[1] + 22]))
        res[label] = {"len": len(txt), "hits": hits, "marks": marks}
        # 找「诗曰」类回目标志
        for kw in ("詩曰", "诗曰", "有詩", "詞曰"):
            c = txt.count(kw)
            if c:
                print("    '%s' 出现 %d 次" % (kw, c))
        # 回目联句：用「第一回」在 C 中的 OCR 形态探测
        for probe in ("東鬥君", "东斗君", "雲霄被謫", "皇甫敬"):
            k = txt.find(probe)
            if k >= 0:
                print("    探针 %r @%d -> %s" % (probe, k, txt[max(0, k - 30):k + 30]))

    with open(os.path.join(BASE, "work", "zy_hui_raw.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False)
    print("\n-> work/zy_hui_raw.json")


if __name__ == "__main__":
    main()
