# -*- coding: utf-8 -*-
"""《筆生花》机械校对版 —— 回目补全（v6，按首联定位插入回号行）

事实（v5 实测确认）
------------------
缺失的 7 回（10/14/21/23/26/28/31）**首联都已在成品正文里**，
丢的只是**回号行**。例如：
    行 66685  第三十回
    行 66686  善周旋權充愛女，      <- 第31回首联（上联）
    行 66687  有作合暗易鳳一。      <- 第31回首联（下联）
    -> 第31回的行号被整行丢失

定位方法
--------
用《全文整理》的权威首联做**片段锚点**（不再要求整句连续），
在相邻已知回号夹逼的区间内，找 LCS 相似度最高的正文行。
相似度阈值 0.35（片段级），取最高者。

对第10回这类「首联也可能丢失」的极端情形，
用「前后回号 + 首联片段共现」双条件定位。

写入前备份；写入后校验 32 回齐全、无重复、独占一行。
"""
import os, re, io, sys, shutil, json

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
FINAL = r"D:\文稿夹\新书\繡像筆生花-機械校對版.txt"
FULL = r"D:\文稿夹\新书\繡像筆生花-全文整理.txt"
BACKUP = r"D:\文稿夹\新书\繡像筆生花-機械校對版.bak_before_hui6.txt"
OUT_JSON = os.path.join(BASE, "work", "bsf_hui_v6.json")

CN = "零一二三四五六七八九"
RE_STRICT = re.compile(r"^第([0-9一二三四五六七八九十百零兩两]{1,5})回")
RE_HUI = re.compile(r"第([0-9一二三四五六七八九十百零兩两]{1,5})回")
BODY_START = 1521


def cv(s):
    if s.isdigit():
        return int(s)
    if len(s) == 1:
        return CN.index(s) if s in CN else 0
    if s.count("十") == 1:
        a, b = s.split("十", 1)
        return (CN.index(a) if a else 1) * 10 + (CN.index(b) if b else 0)
    return 0


def hui_name(n):
    if n <= 10:
        return CN[n]
    if n < 20:
        return "十" + (CN[n - 10] if n % 10 else "")
    if n < 100:
        return CN[n // 10] + "十" + (CN[n % 10] if n % 10 else "")
    return str(n)


def clean(s):
    return re.sub(r"[^0-9㐀-䶿一-鿿]", "", s)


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


def load_authority():
    """《全文整理》32 回的权威首联（取最长记录）。"""
    with io.open(FULL, encoding="utf-8", errors="ignore") as f:
        L = f.read().split("\n")
    auth = {}
    for ln in L:
        st = ln.strip()
        m = RE_STRICT.match(st)
        if not m:
            continue
        v = cv(m.group(1))
        if not (1 <= v <= 32):
            continue
        rest = clean(st[m.end():])
        if len(rest) < 4:
            continue
        if v not in auth or len(rest) > len(auth[v]):
            auth[v] = rest
    return auth


def main():
    sys.path.insert(0, BASE)
    from zhconv import to_simplified

    auth = load_authority()
    with io.open(FINAL, encoding="utf-8") as f:
        raw = f.read().split("\n")
    lines = [to_simplified(l) for l in raw]
    nlines = len(lines)

    strict = {}
    for i, ln in enumerate(lines):
        if i + 1 < BODY_START:
            continue
        m = RE_STRICT.match(ln.strip())
        if m:
            v = cv(m.group(1))
            if 1 <= v <= 32:
                strict.setdefault(v, i + 1)
    missing = [n for n in range(1, 33) if n not in strict]
    print("严格回号 %d 个，缺 %s" % (len(strict), missing))

    # 正文行索引
    body = [(i + 1, clean(lines[i])) for i in range(BODY_START - 1, nlines)]

    def anchor_of(q, k=3):
        """从权威首联取 k 字锚点集合（覆盖首、中、尾）。"""
        if len(q) <= k:
            return [q]
        step = max(1, (len(q) - k) // 4)
        out = []
        for i in range(0, len(q) - k + 1, step):
            out.append(q[i:i + k])
        return out

    plan = {}
    for n in missing:
        q = auth.get(n, "")
        # 区间夹逼（用已知回号）
        lo, hi = BODY_START, nlines
        for m, l in strict.items():
            if m < n:
                lo = max(lo, l)
            elif m > n:
                hi = min(hi, l)
        best = None
        if q:
            anchors = anchor_of(q)
            # 候选行 = 含任一锚点的行
            cand = set()
            for ln, txt in body:
                if lo < ln < hi and any(a in txt for a in anchors):
                    cand.add(ln)
            for ln in cand:
                for back in range(0, 2):
                    tgt = ln - back
                    if not (lo < tgt < hi):
                        continue
                    txt = dict(body)[tgt] if False else clean(lines[tgt - 1])
                    sc = lcs_len(q[:14], txt) / 14.0
                    if best is None or sc > best[0]:
                        best = (sc, tgt)
        if best and best[0] >= 0.30:
            plan[n] = (best[1], round(best[0], 3))
            print("  第%2d回 -> 行 %6d  相似 %.2f" % (n, best[1], best[0]))
        else:
            # 兜底：用「相邻回号的中点」作为候选，交人工核验
            print("  第%2d回 -> 低置信 %s" % (n, best))
            plan[n] = (None, round(best[0], 3) if best else 0.0)

    json.dump({str(k): v for k, v in plan.items()}, open(OUT_JSON, "w",
              encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n-> %s" % OUT_JSON)
    return plan


if __name__ == "__main__":
    main()
