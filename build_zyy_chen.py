# -*- coding: utf-8 -*-
"""《再生缘》精校本 -> 标点监督源（含留出集泄漏剔除）。

泄漏问题
--------
pdata6 的留出集 test.npz（53,633 字）是**《再生缘》的繁体排印片段**
（实测：与陈端生精校本字符集重合 98.2%，同书不同段）。
若把简体精校本整本入训练集，那几卷内容会以**简体形态**泄漏进训练，
使「留出《再生缘》」这一指标失去意义。

处理
----
在精校本中定位与 test 重合的段落，按**行**剔除（韵句/段落不撕裂）。
剔除后剩余部分仍可作训练监督。

输出
----
  work/zyy_chen_simp.npz / work/zyy_chen_trad.npz
"""
import os
import re
import json
import argparse
import collections

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
CHEN = r"D:\文稿夹\新书\再生缘-陈端生.txt"
PDATA6 = os.path.join(BASE, "pdata6")

RE_HAN = re.compile(r"[一-鿿]")
PUNCT_MAP = {"，": 1, "。": 2, "？": 3, "！": 4, "：": 1, "；": 1, "、": 1}
SKIP = set("“”‘’\"'（）()《》〈〉[]【】〔〕—…·　 \t\r\n-_.、")
RE_HUI_TITLE = re.compile(r"^第[0-9一二三四五六七八九十百零]+回")

try:
    import opencc
    _cc = opencc.OpenCC("t2s")
    _ct = opencc.OpenCC("s2t")
except Exception:
    _cc = _ct = None


def t2s(s):
    return _cc.convert(s) if _cc else s


def s2t(s):
    return _ct.convert(s) if _ct else s


def read(p):
    return open(p, encoding="utf-8", errors="replace").read()


def split_body(s):
    lines = s.split("\n")
    start = None
    for i, l in enumerate(lines):
        t = l.strip()
        if RE_HUI_TITLE.match(t) and (l.startswith("　") or l.startswith("  ")):
            start = i
            break
    if start is None:
        raise SystemExit("未找到正文起点")
    end = len(lines)
    for i in range(start, len(lines)):
        if "全书完" in lines[i]:
            end = i
            break
    return lines[start:end]


def tokenize(text):
    toks, labs = [], []
    for ch in text:
        if ch in PUNCT_MAP:
            if toks:
                labs[-1] = PUNCT_MAP[ch]
        elif RE_HAN.match(ch):
            toks.append(ch)
            labs.append(0)
    return toks, labs


def load_pdata6_test():
    v = json.load(open(os.path.join(PDATA6, "vocab.json"), encoding="utf-8"))
    inv = {i: c for c, i in v.items()}
    d = np.load(os.path.join(PDATA6, "test.npz"), allow_pickle=True)
    txt = "".join(inv.get(int(i), "") for i in d["x"])
    return t2s("".join(RE_HAN.findall(txt)))


def find_leak_lines(body_lines, test_simp, win=10, step=200):
    """返回需要剔除的行下标集合。"""
    # 每行在简体流里的字符区间
    spans = []
    pos = 0
    for i, l in enumerate(body_lines):
        t = l.strip()
        h = "".join(RE_HAN.findall(t))
        spans.append((pos, pos + len(h), i))
        pos += len(h)
    full = "".join(RE_HAN.findall("".join(l.strip() for l in body_lines)))

    hit_pos = []
    probes = 0
    for k in range(0, len(test_simp) - win, step):
        p = test_simp[k:k + win]
        if len(p) < win:
            break
        probes += 1
        j = full.find(p)
        while j >= 0:
            hit_pos.append(j)
            j = full.find(p, j + 1)
            if len(hit_pos) > 4000:
                break
        if len(hit_pos) > 4000:
            break
    print("   探针 %d 个，命中位置 %d 个" % (probes, len(hit_pos)))
    if not hit_pos:
        return set(), 0
    # 命中位置 -> 行号
    drop = set()
    for j in hit_pos:
        for a, b, i in spans:
            if a <= j < b:
                drop.add(i)
                break
    # 命中区间跨度
    lo, hi = min(hit_pos), max(hit_pos)
    n_cover = sum(1 for a, b, i in spans if b > lo and a < hi)
    print("   命中区间 [%d, %d)，涉及 %d 行" % (lo, hi, n_cover))
    return drop, n_cover


def save(path, chars, labels, holdout=0):
    vocab = {"\n": 0}
    for c in chars:
        if c not in vocab:
            vocab[c] = len(vocab)
    x = np.array([vocab[c] for c in chars], dtype=np.int32)
    y = np.array(labels, dtype=np.int64)
    if holdout and len(chars) > holdout:
        cut = len(chars) - holdout
        trx, try_ = x[:cut], y[:cut]
        tex, tey = x[cut:], y[cut:]
    else:
        trx, try_ = x, y
        tex = tey = np.array([], dtype=np.int32)
    np.savez_compressed(path, train_x=trx, train_y=try_,
                        test_x=tex, test_y=tey)
    with open(path.replace(".npz", ".vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)
    return len(trx), len(tex)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", type=int, default=60000)
    ap.add_argument("--exclude-hui", default="",
                    help="要排除的回号（逗号分隔，如 第七十三回,第八十回）。"
                         "用于把评测留出回从训练源里剔除，避免同源泄漏")
    args = ap.parse_args()

    s = read(CHEN)
    body_lines = split_body(s)
    raw = "\n".join(l.strip() for l in body_lines if l.strip())
    print("正文段 %d 行，%d 字符" % (len(body_lines), len(raw)))

    print("[泄漏剔除] 与 pdata6 留出集重合的段落：")
    test_simp = load_pdata6_test()
    drop, n_cover = find_leak_lines(body_lines, test_simp)
    print("   需剔除 %d 行" % len(drop))

    keep = [l for i, l in enumerate(body_lines) if i not in drop]

    # 剔除指定的「回」（评测留出回）——按回号整块剔除，不撕裂段落
    ex_hui = [x.strip() for x in args.exclude_hui.split(",") if x.strip()]
    if ex_hui:
        print("[留出剔除] 排除回号: %s" % ", ".join(ex_hui))
        keep2, cur_ex = [], False
        n_before = len(keep)
        for l in keep:
            t = l.strip()
            m = RE_HUI_TITLE.match(t)
            if m:
                cur_ex = m.group(0) in ex_hui
            if not cur_ex:
                keep2.append(l)
        print("   剔除 %d 行，保留 %d / %d 行"
              % (n_before - len(keep2), len(keep2), n_before))
        keep = keep2

    print("   保留 %d / %d 行" % (len(keep), len(body_lines)))

    # 繁简两个版本。
    #
    # **2026-10-29 修正的 bug**：原写法是
    #     for tag, txt in (("simp", raw), ("trad", s2t(raw))):
    #         for l in keep: ... tokenize(l) ...
    # 循环变量 `txt`（含 s2t 转换结果）**从未被使用** ——
    # 循环体里用的是 `keep` 里的原始简体行。
    # 结果 zyy_chen_trad.npz 与 zyy_chen_simp.npz **完全相同**，
    # 导致：
    #   * pdata10 里「再生缘繁」这一路其实是简体的重复（浪费 60 万字符配额）；
    #   * 泄漏审计误判 evalF_trad「无重叠」（繁体评测集 vs 实际简体的训练源）。
    # 现在改为：**逐行**做 s2t 转换后再 tokenize。
    for tag, conv in (("simp", "keep"), ("trad", "s2t")):
        chars, labels = [], []
        for l in keep:
            t = l.strip()
            if not t:
                continue
            if conv == "s2t":
                t = s2t(t)
            tk, lb = tokenize(t)
            if not tk:
                continue
            chars.extend(tk)
            labels.extend(lb)
            chars.append("\n")
            labels.append(0)
        out = os.path.join(BASE, "work", "zyy_chen_%s.npz" % tag)
        ntr, nte = save(out, "".join(chars), labels, args.holdout)
        dc = collections.Counter(labels)
        names = {0: "NONE", 1: "，", 2: "。", 3: "？", 4: "！"}
        print("=== %s ===" % tag)
        print("   train %d / test %d 字" % (ntr, nte))
        print("   标点分布:", {names.get(k, k): v for k, v in sorted(dc.items())})
        print("   句界密度 %.2f%%"
              % (100.0 * sum(v for k, v in dc.items() if k > 0) / max(1, len(labels))))
        # 抽样验证字形确实不同
        print("   样例: %s" % "".join(chars[:40]))
        print("   -> %s" % out)


if __name__ == "__main__":
    main()
