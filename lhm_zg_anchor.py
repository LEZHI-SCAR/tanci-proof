# -*- coding: utf-8 -*-
"""誊印本 -> 晋江版的鲁棒粗定位（字符指纹法）。

背景
----
誊印本(繁体影印 OCR) 与 晋江版(简体精校) 是**同一底本**，但：
  * 誊印本是**竖排**：RapidOCR 把每个竖列当成一行输出（一行 20-24 字）
  * OCR 讹字率高：4-gram 精确匹配率仅 0.20，长锚点几乎找不到

因此不能靠长串精确匹配定位，必须用**对字符级噪声鲁棒**的指纹。

方法
----
1. 字符集合指纹：把一段文本的字符多重集压缩成 top-N 字符集合，
   OCR 错 20 个字不改变集合主体。
2. 用 64 字滑窗对 A(晋江版全文) 建指纹倒排索引（哈希到 top-16 集合）。
3. 对 B(誊印本) 的每个 64 字滑窗，在索引里找同指纹的 A 位置；
   若无命中，退化为 top-24 集合的 Jaccard 近似匹配。
4. 命中位置序列做**单调性过滤 + 中位平滑**，得到粗映射。
5. 再在粗映射邻域做字符级 DP 精对齐，迁移标点。

输出：work/lhm_zg_anchor.json（每册 -> A 中的位置锚点）
"""
import os
import re
import sys
import json
import glob
import hashlib
import collections
import argparse

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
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


def jj_text():
    d = os.path.join(NEWBOOK, "榴花梦晋江版")
    fs = [p for p in glob.glob(os.path.join(d, "*.txt"))
          if "全文" not in os.path.basename(p)]
    fs = sorted(fs, key=_num)
    return "".join(han(s2t(read(p))) for p in fs)


def zg_files():
    d = os.path.join(NEWBOOK, "榴花梦-李桂玉", "誊印全本")
    fs = [p for p in glob.glob(os.path.join(d, "*.txt"))
          if "附册" not in os.path.basename(p)]
    return sorted(fs, key=_num)


def zg_pages(p):
    """-> [(页号, 文本)]，页内按 OCR 行序拼接。"""
    raw = read(p)
    segs = re.split(r"=+\s*第\s*\d+\s*页\s*=+", raw)
    out = []
    for i, s in enumerate(segs):
        ls = [ln for ln in s.split("\n") if RE_HAN.search(ln)]
        if not ls:
            continue
        out.append((i, han(s2t("".join(ls)))))
    return out


# ------------------------------------------------------------ 指纹
def fingerprint(t, top=16):
    c = collections.Counter(t)
    return frozenset(ch for ch, _ in c.most_common(top))


def fp_key(fp):
    return hashlib.blake2b(
        "".join(sorted(fp)).encode("utf-8"), digest_size=8).hexdigest()


def build_index(A, win=64, top=16, stride=16):
    """A 的滑窗指纹倒排索引。"""
    idx = collections.defaultdict(list)
    for s in range(0, max(1, len(A) - win + 1), stride):
        fp = fingerprint(A[s:s + win], top)
        idx[fp_key(fp)].append(s)
    return idx


def locate(bwin, A, idx, win=64, top=16, top2=24, radius=None):
    """在 A 中为 bwin 找位置。先精确指纹，再 Jaccard 退避。"""
    fp = fingerprint(bwin, top)
    lst = idx.get(fp_key(fp))
    if lst:
        return lst[0], "exact"
    # 退避：取 top2 集合与 A 中候选窗口比对
    fp2 = fingerprint(bwin, top2)
    best, bestj = -1, 0.0
    for s in range(0, max(1, len(A) - win + 1), 16):
        a2 = frozenset(ch for ch, _ in collections.Counter(A[s:s + win]).most_common(top2))
        inter = len(fp2 & a2)
        j = inter / max(1, len(fp2 | a2))
        if j > bestj:
            bestj, best = j, s
    if bestj >= 0.55:
        return best, "jac%.2f" % bestj
    return -1, "miss"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--books", type=int, default=6)
    ap.add_argument("--win", type=int, default=64)
    ap.add_argument("--top", type=int, default=16)
    ap.add_argument("--out", default="work/lhm_zg_anchor.json")
    args = ap.parse_args()

    A = jj_text()
    print("A(晋江版) %d 字" % len(A))
    idx = build_index(A, args.win, args.top)
    print("指纹索引 %d 桶" % len(idx))

    res = {}
    for p in zg_files()[:args.books]:
        pages = zg_pages(p)
        anchors = []
        hit = 0
        for pno, txt in pages:
            for off in range(0, max(1, len(txt) - args.win + 1), args.win):
                bw = txt[off:off + args.win]
                if len(bw) < args.win // 2:
                    continue
                pos, how = locate(bw, A, idx, args.win, args.top)
                if pos >= 0:
                    hit += 1
                anchors.append({"p": pno, "off": off, "a": pos, "how": how})
        # 单调性：只保留使 a 递增的锚点
        mono = []
        best = -1
        for a in anchors:
            if a["a"] > best:
                mono.append(a)
                best = a["a"]
        span = (mono[0]["a"], mono[-1]["a"]) if mono else (-1, -1)
        print("%-40s 锚点 %4d 命中 %4d 单调 %4d  A跨度 [%d..%d]"
              % (os.path.basename(p)[:38], len(anchors), hit, len(mono),
                 span[0], span[1]))
        res[os.path.basename(p)] = {
            "pages": len(pages), "anchors": mono,
            "a_span": span, "n_hit": hit,
        }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False)
    print("-> %s" % args.out)


if __name__ == "__main__":
    main()
