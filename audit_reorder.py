# -*- coding: utf-8 -*-
"""正序重排全书验收：随机抽样页，检验「页内行序」是否与 1998 韵句序单调一致。

方法：
  1. 从 誊印全本_正序\\*.txt 随机抽 N 册、每册取中位页；
  2. 每行按 7 字格律切块（誊印 OCR 常把 2~3 韵句并成一列，长度 13/14/20/21）；
  3. 两侧统一转简体（opencc t2s）后，用字符多重集重合率在 1998 韵句全文范围
     找最佳匹配（无窗口限制，避免前向偏移依赖）；
  4. 统计匹配下标的相邻单调率 + LIS（最长递增子序列）占比；
  5. 与「旧序」同一批页做对比。

判定标准：
  命中率 = 匹配分 >= 0.55 的块占比
  单调率 = (匹配下标严格递增的相邻对) / (有效相邻对)
  若 新序 单调率 >> 旧序 单调率 => 验收通过
"""
import config_paths as _cfg
import os
import re
import sys
import glob
import random
import json

import numpy as np
import opencc

sys.path.insert(0, _cfg.BASE)
from lhm_align_line import load_v98_verses

HAN = re.compile(r"[\u3400-\u9fff]")
NEW_DIR = os.path.join(_cfg.NEWBOOK, r"榴花梦-李桂玉\誊印全本_正序")
OLD_DIR = os.path.join(_cfg.NEWBOOK, r"榴花梦-李桂玉\誊印全本")
T2S = opencc.OpenCC("t2s")
PAGE_RE = re.compile(r"^=+\s*第\s*(\d+)\s*页\s*=+\s*$")
CHUNK = 60000          # 分块大小，控制内存


def split_pages(path):
    raw = open(path, encoding="utf-8", errors="replace").read()
    parts = re.split(r"^=+\s*第\s*(\d+)\s*页\s*=+\s*$", raw, flags=re.M)
    out = {}
    for i in range(1, len(parts), 2):
        out[int(parts[i])] = parts[i + 1]
    return out


def page_blocks(body, maxlen=28):
    """取该页正文行，按 7 字格律切块。返回 [(块文本, 所属行号)]"""
    lines = []
    for ln in body.split("\n"):
        s = ln.strip()
        if not s or PAGE_RE.match(s):
            continue
        if "无识别文字" in s:
            continue
        h = "".join(HAN.findall(s))
        if len(h) < 4:
            continue
        lines.append(h)
    blocks = []
    for li, h in enumerate(lines):
        for j in range(0, len(h), 7):
            seg = h[j:j + 7]
            if len(seg) >= 4:
                blocks.append((seg, li))
    return blocks


def build_codes(seqs, sentinel, mp=None):
    """两侧共用同一张码表，保证编码可比。返回 (codes, lens, map)。"""
    if mp is None:
        mp = {}
        nxt = 0
        for s in seqs:
            for ch in s:
                if ch not in mp:
                    mp[ch] = nxt
                    nxt += 1
    MAXL = 7
    B = np.full((len(seqs), MAXL), sentinel, dtype=np.int32)
    L = np.zeros(len(seqs), dtype=np.int32)
    for i, s in enumerate(seqs):
        chs = list(s)[:MAXL]
        L[i] = len(chs)
        for j, c in enumerate(chs):
            B[i, j] = mp.get(c, sentinel)
    return B, L, mp


def best_match(UB, UL, VB, VL, sentinel):
    """对每个查询块，在 1998 全库找最佳匹配。返回 (下标数组, 分数数组)。"""
    M = UB.shape[0]
    best = np.zeros(M, dtype=np.int64)
    bsc = np.zeros(M, dtype=np.float32)
    p = np.arange(UB.shape[1])
    # 掩码：axis2 = UB 的字符位，axis3 = TB 的字符位
    okv = (p[None, :] < UL[:, None])[:, None, :, None]     # (M,1,7,1)
    for lo in range(0, VB.shape[0], CHUNK):
        hi = min(lo + CHUNK, VB.shape[0])
        TB = VB[lo:hi]
        lt = VL[lo:hi]
        okt = (p[None, :] < lt[:, None])[None, :, None, :]  # (1,b,1,7)
        eq = (UB[:, None, :, None] == TB[None, :, None, :]) & \
             okv & okt
        cnt = eq.sum(axis=(2, 3)).astype(np.float32)
        np.minimum(cnt, UL[:, None].astype(np.float32), out=cnt)
        den = np.maximum(UL[:, None].astype(np.float32), 1)
        S = cnt / den
        j = np.argmax(S, axis=1)
        s = S[np.arange(M), j]
        upd = s > bsc
        best[upd] = lo + j[upd]
        bsc[upd] = s[upd]
    return best, bsc


def lis_len(seq):
    """最长严格递增子序列长度（双指针 O(n log n)）。"""
    tails = []
    import bisect
    for x in seq:
        i = bisect.bisect_left(tails, x)
        if i == len(tails):
            tails.append(x)
        else:
            tails[i] = x
    return len(tails)


def main():
    nbooks = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20261030

    print("载入 1998 韵句…", flush=True)
    vs = load_v98_verses(verbose=True)
    vtexts = [T2S.convert(v[1]) for v in vs]      # 统一到简体
    VB, VL, mp = build_codes(vtexts, -1)
    print("  1998 韵句 %d 条, 矩阵 %s" % (len(vtexts), VB.shape), flush=True)

    new_files = sorted(glob.glob(os.path.join(NEW_DIR, "*.txt")))
    old_map = {os.path.basename(p): p
               for p in glob.glob(os.path.join(OLD_DIR, "*RapidOCRver*.txt"))}

    rng = random.Random(seed)
    picks = rng.sample(range(len(new_files)), min(nbooks, len(new_files)))

    res = {"new": [], "old": []}
    for fi in picks:
        nf = new_files[fi]
        of = old_map.get(os.path.basename(nf))
        if of is None:
            continue
        nd = split_pages(nf)
        od = split_pages(of)
        for tag, d in (("new", nd), ("old", od)):
            if not d:
                continue
            pgs = sorted(d)
            pg = pgs[len(pgs) // 2]
            blocks = page_blocks(d[pg])
            if len(blocks) < 6:
                continue
            texts = [T2S.convert(b[0]) for b in blocks]
            UB, UL, _ = build_codes(texts, -1, mp)
            best, sc = best_match(UB, UL, VB, VL, -1)
            ok = sc >= 0.55
            idxs = best[ok]
            pairs = mono = 0
            for a, b in zip(idxs[:-1], idxs[1:]):
                pairs += 1
                if b > a:
                    mono += 1
            lr = lis_len(idxs.tolist()) / max(len(idxs), 1)
            res[tag].append({
                "file": os.path.basename(nf), "page": pg,
                "nblk": len(blocks), "hit": float(ok.mean()),
                "mono": (mono / pairs) if pairs else 0.0,
                "lis": float(lr), "pairs": pairs,
            })
            if tag == "new":
                print("  %-32s p%-5d 块%-3d 命中%.2f 单调%.2f LIS%.2f"
                      % (os.path.basename(nf)[:32], pg, len(blocks),
                         ok.mean(), (mono / pairs) if pairs else 0, lr), flush=True)

    def agg(tag):
        arr = res[tag]
        if not arr:
            return None
        return (float(np.mean([a["hit"] for a in arr])),
                float(np.mean([a["mono"] for a in arr])),
                float(np.mean([a["lis"] for a in arr])),
                float(np.mean([a["pairs"] for a in arr])),
                len(arr))

    print("\n========== 验收汇总 ==========")
    for tag in ("old", "new"):
        a = agg(tag)
        if not a:
            print("  %-4s 无样本" % tag)
            continue
        hit, mono, lr, pm, n = a
        print("  %-4s 样本 %-3d  命中率 %.4f  相邻单调率 %.4f  LIS占比 %.4f  平均相邻对 %.1f"
              % (tag, n, hit, mono, lr, pm))

    with open(os.path.join(_cfg.BASE, r"work\reorder_audit.json"),
              "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("明细已存 work/reorder_audit.json")


if __name__ == "__main__":
    main()
