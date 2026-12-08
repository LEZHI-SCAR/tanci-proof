# -*- coding: utf-8 -*-
"""逐页**切分起点校正**。

问题：OCR 漏字/多字 -> 该页按 5 字切分的**起点**可能偏移，
      于是整页的列边界全错。表现为 K-gram 命中率在该页骤降。

解法：对每一页，在页内尝试所有切分起点 offset (0..4)，
      用「与 A 源的 K-gram 命中率」选最优 offset。
      -> 逐页自适应，不依赖全局假设。

同时检验列长是否真为 5：对每页尝试 (colchars, offset) 网格。

产出：work/zyB_clean2.txt / work/zyC_clean2.txt + 校正记录
"""
import os
import re
import sys
import glob
import json
import collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
NEWBOOK = r"D:\文稿夹\新书"

try:
    import opencc
    CC = opencc.OpenCC("s2t")
except Exception:
    CC = None

RE_HAN = re.compile(r"[一-鿿]")


def read(p):
    return open(p, encoding="utf-8", errors="ignore").read()


def s2t(s):
    return CC.convert(s) if CC else s


def han(s):
    return "".join(c for c in s if "一" <= c <= "鿿")


def _num(p):
    m = re.search(r"(\d+)", os.path.basename(p))
    return int(m.group(1)) if m else 9999


def raw_pages(p):
    raw = read(p)
    parts = re.split(r"=+\s*第\s*(\d+)\s*页\s*=+", raw)
    out = []
    for i in range(1, len(parts) - 1, 2):
        pno = int(parts[i])
        seg = parts[i + 1]
        ls = [ln.strip() for ln in seg.split("\n") if RE_HAN.search(ln)]
        out.append((pno, ls))
    return out


def load_a():
    rawA = read(os.path.join(NEWBOOK, "再生缘-陈端生.txt"))
    A = han(s2t(rawA))
    # 正文起点
    j = A.find("東鬥君雲霄被謫")
    return A, A[j:]


def build_idx(A, K):
    return set(A[i:i + K] for i in range(len(A) - K + 1))


def score(text, idx, K):
    if len(text) < K:
        return 0.0
    hits = 0
    tot = 0
    for i in range(0, len(text) - K + 1, 2):
        tot += 1
        if text[i:i + K] in idx:
            hits += 1
    return hits / max(1, tot)


def main():
    A, A_body = load_a()
    K = 6
    idx = build_idx(A, K)
    print("A %d 字，K=%d 索引 %d" % (len(A), K, len(idx)))

    for label, d in (("B", "再生緣_NLC892_抄本"),
                      ("C", "再生緣全傳_CADAL_IA")):
        fs = sorted(glob.glob(os.path.join(NEWBOOK, d, "*.txt")), key=_num)
        out_cols = []
        recs = []
        # 网格：列长 x 起点
        grid = [(cc, off) for cc in (5,) for off in range(5)]
        for p in fs:
            for pno, ls in raw_pages(p):
                B = "".join(ls)
                if len(B) < 40:
                    if B:
                        out_cols.append(B)
                    continue
                best = (0.0, 0, 5)   # (score, offset, colchars)
                for cc, off in grid:
                    t = B[off:]
                    cols = [t[i:i + cc] for i in range(0, len(t), cc)]
                    probe = "".join(cols[:40])
                    sc = score(probe, idx, K)
                    if sc > best[0]:
                        best = (sc, off, cc)
                sc, off, cc = best
                t = B[off:]
                cols = [t[i:i + cc] for i in range(0, len(t), cc)]
                out_cols.extend(cols)
                recs.append({"file": os.path.basename(p), "page": pno,
                             "off": off, "colchars": cc, "score": round(sc, 4),
                             "chars": len(B)})
        text = s2t("".join(out_cols))
        op = os.path.join(BASE, "work", "zy%s_clean2.txt" % label)
        with open(op, "w", encoding="utf-8") as f:
            f.write(text)
        offs = collections.Counter(r["off"] for r in recs)
        print("\n=== %s 逐页校正 ===" % label)
        print("  页 %d，字 %d" % (len(recs), len(text)))
        print("  起点分布 %s" % dict(offs))
        hi = sum(1 for r in recs if r["score"] > 0.05)
        print("  页命中 K=6 率 >0.05 的: %d / %d (%.1f%%)" % (hi, len(recs), 100.0 * hi / max(1, len(recs))))
        # 整体同源度
        for KK in (4, 6, 8):
            ix = build_idx(A, KK)
            print("   全局 K=%d 命中率 %.4f" % (KK, score(text, ix, KK)))
        with open(os.path.join(BASE, "work", "zy%s_fix.json" % label), "w", encoding="utf-8") as f:
            json.dump(recs, f, ensure_ascii=False)
        print("  -> %s" % op)


if __name__ == "__main__":
    main()
