# -*- coding: utf-8 -*-
"""
卷级双版本对照（修正版）。

问题：1998 版按原书 360 卷编排，晋江版只有 126 卷，
     按「册」对齐会在跨卷处断链（第 2 册起锚点为 0）。

解法：把两边都切成**卷级片段**再做对齐。
  - 晋江版：文件名即卷号（127 段）
  - 1998 版：正文里「第N卷」标记切分（卷号 1..N）
  - 用卷内字符流互相检索，找到「1998 版第 k 卷 ≈ 晋江版第 j 卷」的映射
  - 在卷内做字符级 DP 比较标点

这样即使两版卷数不同、编次不同，也能在卷的粒度上对齐。
"""
import os
import re
import sys
import json
import glob
import argparse
import bisect
import collections

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"
LABELS = ["NONE", "，", "。", "？", "！"]
L2I = {c: i for i, c in enumerate(LABELS)}
RE_HAN = re.compile(r"[一-鿿]")
RE_PUNCT = re.compile(r"[，。！？]")
RE_JUAN = re.compile(r"^\s*第([一二三四五六七八九十百零]+)卷\s*$")


def read(p):
    return open(p, encoding="utf-8", errors="ignore").read()


def strip_pages(s):
    return re.sub(r"=+\s*第\s*\d+\s*页\s*=+\n?", "", s)


def tokenize_labeled(s):
    toks, labs = [], []
    for ch in s:
        if RE_PUNCT.match(ch):
            if toks:
                labs[-1] = L2I[ch]
        elif RE_HAN.match(ch):
            toks.append(ch)
            labs.append(0)
        elif ch == "\n":
            toks.append("\n")
            labs.append(0)
    return toks, labs


def _num(p):
    m = re.match(r"(\d+)", os.path.basename(p))
    return int(m.group(1)) if m else 9999


def cn2int(s):
    if s == "十":
        return 10
    D = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
         "六": 6, "七": 7, "八": 8, "九": 9}
    if "百" in s:
        a, b = s.split("百")
        return (D.get(a, 1) if a else 1) * 100 + (cn2int(b) if b else 0)
    if "十" in s:
        a, b = s.split("十")
        return (D.get(a, 1) if a else 1) * 10 + (D.get(b, 0) if b else 0)
    v = 0
    for c in s:
        v = v * 10 + D.get(c, 0)
    return v


def jj_volumes():
    """-> [(卷号int, 名称, 文本, 标签数组)]"""
    d = os.path.join(NEWBOOK, "榴花梦晋江版")
    fs = [p for p in glob.glob(os.path.join(d, "*.txt"))
          if "全文" not in os.path.basename(p)]
    out = []
    for p in sorted(fs, key=_num):
        bn = os.path.basename(p)
        m = re.match(r"\d+_第(.+)卷\.txt$", bn)
        if not m:
            continue
        toks, labs = tokenize_labeled(read(p))
        if len(toks) < 800:
            continue
        out.append((cn2int(m.group(1)), bn, "".join(toks),
                    np.array(labs, dtype=np.int64)))
    out.sort(key=lambda x: x[0])
    return out


def v98_volumes():
    """1998 版 -> [(卷号int, 名称, 文本, 标签数组)]（按「第N卷」标记切）

    注意：每册开头有「目次」，里面会重复列出后面各卷的「第N卷」字样，
    造成 3050 个标记而实际只有 360 卷。
    过滤规则：正文段的卷标记必须**后面跟着成段的正文**（标点密度达标），
    且同名卷号只保留字符数最大的那一段。
    """
    d = os.path.join(NEWBOOK, "榴花梦（1998版全十册）")
    fs = sorted(glob.glob(os.path.join(d, "*.txt")), key=_num)
    buf = []
    for p in fs:
        buf.append(strip_pages(read(p)))
    s = "\n".join(buf)
    lines = s.split("\n")
    marks = []
    for i, l in enumerate(lines):
        m = RE_JUAN.match(l)
        if m:
            marks.append((i, cn2int(m.group(1))))

    # 先全部切段
    segs = []
    for k, (i0, v0) in enumerate(marks):
        i1 = marks[k + 1][0] if k + 1 < len(marks) else len(lines)
        segs.append((v0, i0, i1))

    # 判定每段是否为「目次里的卷名」：目次段极短且标点密度低
    best = {}
    for (v0, i0, i1) in segs:
        block = "\n".join(lines[i0:i1])
        toks, labs = tokenize_labeled(block)
        if len(toks) < 800:
            continue
        han = sum(1 for c in toks if RE_HAN.match(c))
        sent = sum(1 for v in labs if v > 0)
        dens = sent / max(1, han) * 1000
        if dens < 20:
            continue          # 目次条目，非正文
        if v0 not in best or len(toks) > len(best[v0][2]):
            best[v0] = (v0, "1998#卷%d" % v0, "".join(toks),
                        np.array(labs, dtype=np.int64))
    return [best[k] for k in sorted(best)]


def kg_index(text, K):
    idx = collections.defaultdict(list)
    for i in range(len(text) - K + 1):
        idx[text[i:i + K]].append(i)
    return idx


def hit_rate(probe, idx, K):
    if len(probe) < K:
        return 0.0
    h = 0
    for i in range(len(probe) - K + 1):
        if probe[i:i + K] in idx:
            h += 1
    return h / (len(probe) - K + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--probe", type=int, default=800)
    ap.add_argument("--out", default="work/lhm_volmap.json")
    args = ap.parse_args()
    K = args.K

    jj = jj_volumes()
    v98 = v98_volumes()
    print("晋江版 %d 卷，1998版 %d 卷" % (len(jj), len(v98)))

    # 为每个 1998 卷建索引（体积可控）
    a_full = "".join(v[2] for v in jj)
    a_lab_full = np.concatenate([v[3] for v in jj])
    a_spans = []
    pos = 0
    for v in jj:
        a_spans.append((v[0], pos, pos + len(v[2])))
        pos += len(v[2])
    a_idx = kg_index(a_full, K)
    print("晋江版索引 %d 条" % len(a_idx))

    # 每个 1998 卷找最佳晋江版落点
    rows = []
    for (vno, name, txt, lab) in v98:
        probe = txt[:args.probe]
        best, bestr = -1, 0.0
        for i in range(0, len(probe) - K, 25):
            lst = a_idx.get(probe[i:i + K])
            if not lst:
                continue
            for c in lst[:6]:
                rr = hit_rate(probe, a_idx, K) if False else None
            # 直接用「从 c 起的窗口命中率」近似：统计 probe 中各 kgram 在 c 附近是否存在
            # 更简单：用 c 作为候选起点，计算 probe 全部 kgram 在 a_idx 中的命中位置偏移
            hit = 0
            for j in range(0, len(probe) - K, 5):
                lst2 = a_idx.get(probe[j:j + K])
                if lst2 and any(abs(p - c) < 2000 for p in lst2):
                    hit += 1
            tot = max(1, len(range(0, len(probe) - K, 5)))
            r = hit / tot
            if r > bestr:
                bestr, best = r, c
        rows.append({"v98": vno, "name": name, "chars": len(txt),
                     "jj_pos": best, "rate": bestr})
        if len(rows) % 30 == 0:
            print("  ...%d/%d 卷" % (len(rows), len(v98)), flush=True)

    # 打印映射质量
    good = [r for r in rows if r["rate"] >= 0.25]
    print("\n命中率达标卷 %d / %d" % (len(good), len(rows)))
    rates = sorted((r["rate"] for r in rows), reverse=True)
    print("  top1=%.3f 中位=%.3f" % (rates[0], rates[len(rates) // 2]))
    for r in rows[:20]:
        # 反查是晋江版第几卷
        jv = "?"
        for (vn, s0, s1) in a_spans:
            if s0 <= r["jj_pos"] < s1:
                jv = "jj#%d" % vn
                break
        print("  1998卷%-4d %-12s %7d字 命中%5.2f%% -> %s"
              % (r["v98"], r["name"][-6:], r["chars"], r["rate"] * 100, jv))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "a_spans": a_spans}, f, ensure_ascii=False)
    print("  -> %s" % args.out)


if __name__ == "__main__":
    main()
