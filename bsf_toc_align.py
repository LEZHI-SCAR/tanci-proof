# -*- coding: utf-8 -*-
"""《筆生花》机械校对版 —— 目录区联句与回次的对应（序列对齐法）

问题
----
目录区（1–1520 行）的 32 回联句**行序被打乱**（刻本 OCR 阅读顺序问题），
且第 39 行「港點哉」这类残行说明还夹着版心/图注噪声。
固定「每回 2 行、顺序递增」的假设不成立。

解法：序列对齐
--------------
1. 目录区取所有「像联句」的短行（7~8 字、无标点、无常见虚字尾巴）。
2. 正文区取已知 25 个严格回号行，取其**后 1~2 行**为首联候选。
3. 对「目录联句集合」与「正文首联集合」做序列比对（贪心 + 单调约束），
   建立 目录行 -> 回次 的映射。
4. 剩余 7 个缺回的首联，落在已知回号行之间的空隙里，用
   「夹逼区间内找与目录联句 LCS 最相似者」定位。

繁简差异用 Windows LCMapStringEx 归一到简体后再比对。
"""
import os, re, io, sys, json, collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
FINAL = r"D:\文稿夹\新书\繡像筆生花-機械校對版.txt"

CN = "零一二三四五六七八九"
RE_STRICT = re.compile(r"^第([0-9一二三四五六七八九十百零兩两]{1,5})回\s*$")
# 联句特征：7~8 个汉字、无句读标点
RE_HAN = re.compile(r"[㐀-䶿一-鿿]")
RE_PUNCT = re.compile(r"[，。？！、；：\s]")


def cv(s):
    if s.isdigit():
        return int(s)
    if len(s) == 1:
        return CN.index(s) if s in CN else 0
    if s.count("十") == 1:
        a, b = s.split("十", 1)
        return (CN.index(a) if a else 1) * 10 + (CN.index(b) if b else 0)
    return 0


def is_lianju(s):
    """判断是否像回目联句：7~8 汉字、无标点。"""
    if RE_PUNCT.search(s):
        return False
    n = len(RE_HAN.findall(s))
    return 7 <= n <= 8


def lcs_len(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0] * (len(b) + 1)
        for j, cb in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if ca == cb else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def main():
    sys.path.insert(0, BASE)
    from zhconv import to_simplified

    with io.open(FINAL, encoding="utf-8") as f:
        raw_lines = f.read().split("\n")
    lines = [to_simplified(l) for l in raw_lines]

    # ---------- 目录区候选联句 ----------
    toc_cand = []          # [(行号, 文本)]
    for i, ln in enumerate(lines[:1520]):
        st = ln.strip()
        if is_lianju(st):
            toc_cand.append((i + 1, st))
    print("目录区候选联句：%d 行" % len(toc_cand))

    # ---------- 正文严格回号 + 其后首联 ----------
    strict = {}
    for i, ln in enumerate(lines):
        if i + 1 < 1521:
            continue
        st = ln.strip()
        m = RE_STRICT.match(st)
        if m:
            v = cv(m.group(1))
            if 1 <= v <= 32:
                strict[v] = i + 1
    print("正文严格回号：%d 个，缺 %s"
          % (len(strict), [n for n in range(1, 33) if n not in strict]))

    # 正文首联候选：回号行后 1~2 行中像联句的
    body_lian = {}         # 行号 -> 文本
    for i in range(1520, len(lines)):
        st = lines[i].strip()
        if is_lianju(st):
            body_lian[i + 1] = st

    # ---------- 目录联句 -> 正文首联 的贪心匹配（带单调性） ----------
    # 对每个已知回次，取其回号行之后最近的联句行作为该回首联
    known = sorted(strict.items())
    head_of = {}
    for n, hl in known:
        cand = [ln for ln in body_lian if hl < ln <= hl + 3]
        if cand:
            head_of[n] = min(cand)

    # 建立 目录行 -> 回次：目录联句与各回首联做 LCS，取全局最优（贪心）
    assign = {}
    scores = []
    for tl, ttxt in toc_cand:
        best = (0.0, None)
        for n, bl in head_of.items():
            sc = lcs_len(ttxt, body_lian[bl]) / max(len(ttxt), 1)
            if sc > best[0]:
                best = (sc, n)
        if best[1] is not None and best[0] >= 0.5:
            scores.append((best[0], tl, best[1], ttxt))
    # 贪心：按相似度降序，回次不重复
    scores.sort(reverse=True)
    used_h = set()
    for sc, tl, n, ttxt in scores:
        if n in used_h:
            continue
        used_h.add(n)
        assign[tl] = n
    print("\n目录行 -> 回次 映射（贪心，%d 条）：" % len(assign))
    for tl in sorted(assign):
        print("  行 %5d -> 第%2d回  (%.2f)  %s"
              % (tl, assign[tl], [s for s, t, _, _ in scores if t == tl][0],
                 [x[3] for x in scores if x[1] == tl][0]))

    # ---------- 剩下没匹配上的回次：夹逼区间内找最佳 ----------
    got = set(assign.values())
    todo = [n for n in range(1, 33) if n not in got]
    print("\n未匹配回次 %d 个：%s" % (len(todo), todo))

    # 目录里还没用掉的联句行
    unused = [(tl, t) for tl, t in toc_cand if tl not in assign]
    print("目录中未使用的联句行 %d 个" % len(unused))

    # 回次区间夹逼（用已知回号 + 已定位的首联）
    bounds = sorted(list(strict.items()) + [(n, head_of.get(n)) for n in got
                                           if n in head_of and head_of[n]])
    bounds = [(n, l) for n, l in bounds if l]

    result = {}
    for n in todo:
        lo = 0
        hi = 10 ** 9
        for m, l in bounds:
            if m < n:
                lo = max(lo, l)
            elif m > n:
                hi = min(hi, l)
        # 在 (lo, hi) 内找与目录联句最相似的正文联句行
        best = (0.0, None, None)
        for tl, ttxt in unused:
            for bl, btxt in body_lian.items():
                if not (lo < bl < hi):
                    continue
                sc = lcs_len(ttxt, btxt) / max(len(ttxt), 1)
                if sc > best[0]:
                    best = (sc, bl, ttxt)
        if best[1]:
            result[n] = (best[1], best[0], best[2])
            print("  第%2d回 -> 行 %6d 相似 %.2f  目录联句「%s」"
                  % (n, best[1], best[0], best[2]))
    json.dump({str(k): v[0] for k, v in result.items()},
              open(os.path.join(BASE, "work", "bsf_hui_v4.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n定位 %d 个缺失回 -> work/bsf_hui_v4.json" % len(result))


if __name__ == "__main__":
    main()
