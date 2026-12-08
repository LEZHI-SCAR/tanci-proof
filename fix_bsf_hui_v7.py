# -*- coding: utf-8 -*-
"""《筆生花》机械校对版 —— 回目补全（v7，结构判据法）

思路
----
弹词回目的首联是**严格 7 字段、上下联成对**的联句，且成品的回目布局是：

    第X回                      <- 回号行（独占一行，缩进两格全角空格）
    　　上联七字，             <- 首联上联
    　　下联七字。             <- 首联下联
    　　正文……

已知 25 个回号行可直接观测这个布局。缺失的 7 回表现为：
**在相邻两个已知回号之间，出现了一对 7 字段联句，但没有回号行**。

检测算法
--------
1. 找出所有「7 字联句候选行」：去标点后汉字数 == 7。
2. 找出所有「已知回号行」及其 +1/+2 行的首联对。
3. 扫描全文，找「连续两个 7 字联句行」且**上方无回号行**的位置 —— 即缺回号处。
4. 用《全文整理》权威首联在这些候选点做 LCS 验证，确认回次归属。

这比纯文本匹配稳健得多，因为它用的是**版面结构**而非字符相似度。
"""
import os, re, io, sys, json

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
FINAL = r"D:\文稿夹\新书\繡像筆生花-機械校對版.txt"
FULL = r"D:\文稿夹\新书\繡像筆生花-全文整理.txt"
OUT_JSON = os.path.join(BASE, "work", "bsf_hui_v7.json")

CN = "零一二三四五六七八九"
RE_STRICT = re.compile(r"^第([0-9一二三四五六七八九十百零兩两]{1,5})回\s*$")
RE_HAN = re.compile(r"[㐀-䶿一-鿿]")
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


def clean(s):
    return re.sub(r"[^0-9㐀-䶿一-鿿]", "", s)


def han_count(s):
    return len(RE_HAN.findall(s))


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


def load_auth():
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

    auth = load_auth()
    with io.open(FINAL, encoding="utf-8") as f:
        raw = f.read().split("\n")
    lines = [to_simplified(l) for l in raw]
    n = len(lines)

    strict = {}
    for i, ln in enumerate(lines):
        if i + 1 < BODY_START:
            continue
        m = RE_STRICT.match(ln.strip())
        if m:
            v = cv(m.group(1))
            if 1 <= v <= 32:
                strict.setdefault(v, i + 1)
    missing = [n_ for n_ in range(1, 33) if n_ not in strict]
    print("严格回号 %d 个；缺 %s" % (len(strict), missing))

    # 7 字联句行
    seven = set()
    for i, ln in enumerate(lines):
        if i + 1 < BODY_START:
            continue
        st = ln.strip()
        if st and han_count(st) == 7 and len(st) <= 12:
            seven.add(i + 1)

    # 已知回号后的首联对（验证布局假设）
    print("\n已知回号 + 后续 3 行的联句情况：")
    layout_ok = 0
    for v in sorted(strict):
        hl = strict[v]
        a, b = hl + 1, hl + 2
        ta = lines[a - 1].strip() if a <= n else ""
        tb = lines[b - 1].strip() if b <= n else ""
        hа, hb = han_count(ta), han_count(tb)
        mark = "7-7" if (hа == 7 and hb == 7) else ("7-*" if hа == 7 else "  ")
        if mark == "7-7":
            layout_ok += 1
        if v in (1, 2, 15, 30, 31, 32):
            print("  第%2d回 %6d | %-14s(%d) | %-14s(%d)  %s"
                  % (v, hl, ta[:12], hа, tb[:12], hb, mark))
    print("  布局为「7-7」的已知回：%d / %d" % (layout_ok, len(strict)))

    # 扫描：连续两个 7 字联句行，且其上一行不是回号行
    print("\n=== 疑似缺回号处（连续 7-7 联句对，上方无回号）===")
    cands = []
    for ln in sorted(seven):
        if ln + 1 in seven:
            prev_is_hui = False
            for back in (1, 2):
                if ln - back >= BODY_START and RE_STRICT.match(lines[ln - back - 1].strip()):
                    prev_is_hui = True
            if not prev_is_hui:
                cands.append(ln)
    print("候选 %d 处" % len(cands))

    # 用权威首联验证
    res = {}
    for ln in cands:
        # 该处应属于哪个回次：用「前一个已知回号」和「后一个已知回号」夹逼
        prev_h = max([(v, l) for v, l in strict.items() if l < ln], default=None,
                     key=lambda x: x[1])
        next_h = min([(v, l) for v, l in strict.items() if l > ln], default=None,
                     key=lambda x: x[1])
        lo_v = prev_h[0] if prev_h else 1
        hi_v = next_h[0] if next_h else 32
        gap = [v for v in range(lo_v + 1, hi_v)]
        # 该处首联文本
        t1 = clean(lines[ln - 1])
        t2 = clean(lines[ln]) if ln < n else ""
        pair = t1 + t2
        best = (0.0, None)
        for v in gap:
            q = auth.get(v, "")
            if not q:
                continue
            sc = max(lcs_len(q[:14], t1) / 14.0, lcs_len(q[:14], t2) / 14.0,
                     lcs_len(q, pair) / max(len(q), 1))
            if sc > best[0]:
                best = (sc, v)
        res[ln] = (best[1], round(best[0], 3), lo_v, hi_v)
        if best[1]:
            print("  行 %6d -> 第%2d回 相似 %.2f  [区间 %d..%d]  「%s」/%s"
                  % (ln, best[1], best[0], lo_v, hi_v, t1[:10], t2[:10]))
        else:
            print("  行 %6d -> 无法定回 [区间 %d..%d]  「%s」/%s"
                  % (ln, lo_v, hi_v, t1[:10], t2[:10]))

    json.dump({str(k): v for k, v in res.items()}, open(OUT_JSON, "w",
              encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n-> %s" % OUT_JSON)


if __name__ == "__main__":
    main()
