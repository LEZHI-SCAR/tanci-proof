# -*- coding: utf-8 -*-
"""《榴花梦》誊印影印本 ↔ 1998 版 360 卷：卷级对齐（唯一 4-gram 锚点 + 偏移众数）。

为什么这样设计
--------------
前两版都栽在「散点 OCR 错误」上：
  * 连续 6~40 字探针：全部失配（散布错误打乱连续性）；
  * 稀有种子 + 全文贪心扩展：单次定位要扫 377 万字 × 数百候选，
    360 卷跑不完（实测 40 分钟超时）。

本版换成**全局锚点 + 偏移统计**，复杂度 O(卷长)：
  1. 建誊印本 4-gram 倒排，并标出**只出现一次**的 4-gram；
  2. 对 1998 版的每一卷，取其全部 4-gram，在誊印本里查；
     命中唯一位置的 4-gram 就是一个**精确锚点**（vol_off, teng_off）；
  3. 每个锚点给出一个「偏移量」delta = teng_off - vol_off；
     真锚点的 delta 会在直方图上形成尖峰（散布错误只影响个别锚点，
     而两版同底本 ⇒ 整体偏移稳定）；
  4. 取众数 bin 内的中位数偏移 → 该卷在誊印本中的位置；
  5. 转到页码，再做**跨卷单调性**检查（故事进度必须递增）。

锚点数本身就是对齐质量指标：锚点越多越可信。
"""
import os
import re
import sys
import json
import glob
import argparse
import collections

import opencc

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"
TENG = os.path.join(NEWBOOK, "榴花梦-李桂玉", "誊印全本")
VOLS = os.path.join(BASE, "work", "lhm_v98_vols")

HAN = re.compile(r"[一-鿿]")
PAGE_MARK = re.compile(r"^=+\s*第\s*(\d+)\s*页\s*=+\s*$")
_t2s = opencc.OpenCC("t2s")


def simp(s):
    return _t2s.convert("".join(HAN.findall(s)))


def load_teng():
    files = sorted(glob.glob(os.path.join(TENG, "*.txt")),
                   key=lambda p: (len(os.path.basename(p)), os.path.basename(p)))
    parts, pages = [], []
    off = 0
    for fp in files:
        raw = open(fp, encoding="utf-8", errors="replace").read()
        cur, buf = None, []
        for ln in raw.split("\n"):
            m = PAGE_MARK.match(ln.strip())
            if m:
                if cur is not None:
                    t = simp("".join(buf))
                    pages.append((cur, off, off + len(t)))
                    parts.append(t)
                    off += len(t)
                cur, buf = int(m.group(1)), []
            else:
                buf.append(ln)
        if cur is not None:
            t = simp("".join(buf))
            pages.append((cur, off, off + len(t)))
            parts.append(t)
            off += len(t)
    return "".join(parts), pages, len(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max-post", type=int, default=3,
                    help="4-gram 在誊印本中出现次数 <= 此值才算锚点")
    ap.add_argument("--bin", type=int, default=64, help="偏移直方图 bin 宽")
    ap.add_argument("--out", default=os.path.join(BASE, "work", "lhm_teng_align.json"))
    args = ap.parse_args()

    full, pages, nfile = load_teng()
    print("誊印本：%d 文件 / %d 字 / %d 页块" % (nfile, len(full), len(pages)))

    # 4-gram -> 位置列表（只保留低频）
    k = args.k
    idx = collections.defaultdict(list)
    for i in range(len(full) - k + 1):
        idx[full[i:i + k]].append(i)
    idx = {g: p for g, p in idx.items() if len(p) <= args.max_post}
    print("可作锚点的 %d-gram：%d 条" % (k, len(idx)))

    def off_to_page(o):
        lo, hi = 0, len(pages) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if pages[mid][2] <= o:
                lo = mid + 1
            else:
                hi = mid
        return pages[lo][0] if lo < len(pages) else None

    vols = sorted(int(re.search(r"v(\d+)\.txt$", p).group(1))
                  for p in glob.glob(os.path.join(VOLS, "v*.txt")))
    result = {}
    for vi, v in enumerate(vols):
        p = os.path.join(VOLS, "v%03d.txt" % v)
        if not os.path.exists(p):
            p = os.path.join(VOLS, "v%d.txt" % v)
        t = simp(open(p, encoding="utf-8", errors="replace").read())
        deltas = []
        for i in range(len(t) - k + 1):
            posts = idx.get(t[i:i + k])
            if not posts:
                continue
            if len(posts) == 1:
                deltas.append(posts[0] - i)
        rec = {"n_anchor": len(deltas)}
        if deltas:
            hist = collections.Counter(d // args.bin for d in deltas)
            best_bin, best_n = hist.most_common(1)[0]
            lo = (best_bin) * args.bin - args.bin
            hi = (best_bin + 2) * args.bin
            sel = [d for d in deltas if lo <= d < hi]
            sel.sort()
            med = sel[len(sel) // 2]
            rec.update({"delta": med, "peak": best_n, "n_in_bin": len(sel),
                        "start_off": med, "end_off": med + len(t),
                        "start_page": off_to_page(max(0, med)),
                        "end_page": off_to_page(max(0, med + len(t)))})
        result[str(v)] = rec
        if vi % 60 == 0:
            print("  ...%d/%d 卷" % (vi, len(vols)))

    # 单调性检查
    seq = [(int(v), result[v]) for v in sorted(result, key=lambda x: int(x))]
    prev = -1
    mono_bad = []
    for v, r in seq:
        if "delta" in r:
            if r["start_off"] <= prev:
                mono_bad.append(v)
            prev = r["start_off"]
    print("\n单调性异常卷：%d 个 %s" % (len(mono_bad), mono_bad[:20]))

    noanchor = [v for v, r in seq if r["n_anchor"] == 0]
    print("无锚点卷：%d 个 %s" % (len(noanchor), noanchor[:20]))
    strong = [v for v, r in seq if r.get("peak", 0) >= 3]
    print("强锚点卷（peak>=3）：%d / %d" % (len(strong), len(vols)))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print("输出: %s" % args.out)


if __name__ == "__main__":
    main()
