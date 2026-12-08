# -*- coding: utf-8 -*-
"""《筆生花》回目锚点重建 v3（高效版）。

改进：
  1. 倒排索引 char -> 行号，快速筛候选行（只需含 ≥60% 锚点字符的行）
  2. 回次单调性：第 N 回的位置必然 > 第 N-1 回的位置，缩小搜索窗口
  3. 只补不删：任何情况下都不删除已有行
"""
import re, io, os, sys, json
from collections import defaultdict

FULL = r"D:\文稿夹\新书\繡像筆生花-全文整理.txt"
FINAL = r"D:\文稿夹\新书\繡像筆生花-機械校對版.txt"

CN = {"一":1,"二":2,"三":3,"四":4,"五":5,"六":6,"七":7,"八":8,"九":9,
      "零":0,"〇":0,"两":2,"兩":2}

def cv(s):
    s = s.strip()
    if not s:
        return 0
    if all(c.isdigit() for c in s):
        return int(s)
    total, section = 0, 0
    for c in s:
        if c == "十":
            section = (section or 1) * 10
        elif c == "百":
            section = (section or 1) * 100
        elif c == "千":
            section = (section or 1) * 1000
        elif c in CN:
            section += CN[c]
        else:
            return 0
    return total + section

HUI_LINE = re.compile(r"^\s*第\s*([0-9一二三四五六七八九十百千零〇两兩]{1,8})\s*[回回]")
PUNCT = re.compile(r"[，。、；：？！「」『』《》〈〉…—·\s,.;:?!\"'()（）\[\]【】]")

def strip_punct(s):
    return PUNCT.sub("", s)

def dice(a, b):
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    A, B = set(a), set(b)
    inter = len(A & B)
    return 2.0 * inter / (len(A) + len(B))

def load_anchors():
    lines = io.open(FULL, encoding="utf-8").read().split("\n")
    anchors = {}
    for i, ln in enumerate(lines):
        if i < 100:
            continue
        m = HUI_LINE.match(ln.strip())
        if not m:
            continue
        n = cv(m.group(1))
        if not (1 <= n <= 32) or n in anchors:
            continue
        head = strip_punct(ln.strip()[m.end():])
        nxt = ""
        for j in range(i + 1, min(i + 4, len(lines))):
            if lines[j].strip():
                nxt = strip_punct(lines[j].strip())
                break
        anchors[n] = dict(idx=i, head=head, next=nxt)
    return anchors

def main():
    anchors = load_anchors()
    print("锚点数:", len(anchors))

    raw = io.open(FINAL, encoding="utf-8").read().split("\n")
    body = 0
    for i, ln in enumerate(raw):
        if HUI_LINE.match(ln.strip()):
            body = i
            break
    print("正文起点行:", body, repr(raw[body][:40]))

    # 干净化 + 倒排索引
    clean = [strip_punct(raw[i]) for i in range(len(raw))]
    inv = defaultdict(list)
    for i in range(body, len(raw)):
        for c in set(clean[i]):
            inv[c].append(i)

    existing = {}
    for i, ln in enumerate(raw):
        m = HUI_LINE.match(ln.strip())
        if m:
            n = cv(m.group(1))
            if 1 <= n <= 32:
                existing.setdefault(n, []).append((i, ln.strip()))
    print("现有回号行:", {k: v[0][0] for k, v in sorted(existing.items())})

    results = []
    lo = body
    for n in sorted(anchors):
        a = anchors[n]
        src = a["head"] if len(a["head"]) >= 5 else a["next"]
        best = None
        if src and len(src) >= 4:
            need = set(src)
            cand = defaultdict(int)
            for c in need:
                for i in inv.get(c, ()):
                    cand[i] += 1
            thr = max(2, int(len(need) * 0.6))
            cands = [i for i, k in cand.items() if k >= thr and i >= lo]
            L = len(src)
            for i in cands:
                hl = clean[i]
                for wlen in {max(3, L - 3), max(3, L - 1), L, L + 1, L + 3}:
                    if wlen > len(hl):
                        continue
                    for s in range(0, len(hl) - wlen + 1):
                        sc = dice(src, hl[s:s + wlen])
                        if sc >= 0.62 and (best is None or sc > best[0]):
                            best = (sc, i, hl[s:s + wlen])
        results.append(dict(n=n, idx=a["idx"], head=a["head"], nxt=a["next"],
                            src=src, match=list(best) if best else None,
                            has=n in existing))
        lo = best[1] if best else lo
        bs = f"{best[0]:.2f}@{best[1]} «{best[2][:20]}»" if best else "无"
        print(f"第{n:>2}回 锚{a['idx']:>6} 首联[{src[:22]}] -> {bs} 已有={n in existing}")

    json.dump(results, io.open(r"D:\Program Files\WorkBuddy\bshtmp\work\bsf_anchor.json",
                               "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n缺回号:", [r["n"] for r in results if not r["has"]])
    print("无匹配:", [r["n"] for r in results if not r["match"]])

if __name__ == "__main__":
    main()
