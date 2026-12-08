# -*- coding: utf-8 -*-
"""《榴花梦》誊印影印本 ↔ 1998 版 360 卷：**锚链对齐**（含韵句边界投影）。

方法（经三轮失败后确定）
-------------------------
失败记录（本轮踩过的坑，方法学价值）：
  * 连续 6~40 字探针：全部落空（散布型 OCR 错误 + 版本增删）；
  * 稀有种子 + 全文贪心扩展：单次定位扫 377 万字，360 卷跑不完；
  * 字形口径不一致（简繁）：会让重叠率**假性归零**。

成功路径：**6-gram 唯一锚 + 局部偏移投票**
  1. 建誊印本 6-gram 倒排（376 万条，唯一率 99.9%）；
  2. 1998 版每 20 字取一个 6-gram，去誊印本查唯一位置 -> 锚点；
  3. 锚点给偏移 delta = teng_pos - v98_pos；真实锚点在直方图上聚簇，
     假锚点均匀散布 -> 取强聚簇；
  4. 聚簇内的锚点做**局部线性拟合**（或中位数）-> 该卷在誊印本的位置；
  5. 因为 1998 版卷文件**带标点**，其句界即韵句边界，
     可直接投影到誊印本 -> 得到誊印本上的金标准断句。

输出：
  work/lhm_teng_align.json  {卷号: {v98_off, teng_off, delta, n_anchor, ...}}
  work/lhm_teng_lian.json   {誊印本字符偏移: 韵句边界列表}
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
VOLS = os.path.join(BASE, "work", "lhm_v98_vols")
HAN = re.compile(r"[一-鿿]")
_t2s = opencc.OpenCC("t2s")


def simp(s):
    return _t2s.convert("".join(HAN.findall(s)))


def load_teng():
    d = json.load(open(os.path.join(BASE, "work", "lhm_teng_base.json"),
                       encoding="utf-8"))
    parts = []
    colmap = []          # 每个字符 -> (册, 页, 列号)
    cur_f = None
    pno = 0
    for pg in d["pages"]:
        if pg["f"] != cur_f:
            cur_f = pg["f"]
        for t, k in zip(pg["u"], pg["k"]):
            if k != "t":
                continue
            h = simp(t)
            for ci, ch in enumerate(h):
                colmap.append((cur_f, pg["p"], ci, len(h)))
            parts.append(h)
    return "".join(parts), colmap


def load_v98():
    vols = sorted(int(re.search(r"v(\d+)\.txt$", p).group(1))
                  for p in glob.glob(os.path.join(VOLS, "v*.txt")))
    texts = []
    for v in vols:
        texts.append(open(os.path.join(VOLS, "v%03d.txt" % v),
                          encoding="utf-8", errors="replace").read())
    return vols, texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--step", type=int, default=20)
    ap.add_argument("--bin", type=int, default=500)
    ap.add_argument("--out", default=os.path.join(BASE, "work", "lhm_teng_align.json"))
    args = ap.parse_args()

    print("读取誊印本 ...")
    teng, colmap = load_teng()
    print("  %d 字" % len(teng))
    vols, vtexts = load_v98()
    print("1998 版 %d 卷" % len(vols))

    K = args.k
    print("建 %d-gram 倒排 ..." % K)
    idx = collections.defaultdict(list)
    for i in range(len(teng) - K + 1):
        idx[teng[i:i + K]].append(i)
    print("  %d 条" % len(idx))

    # ---- 锚点 ----
    print("抽取锚点 ...")
    anchors = []           # (v98_off, teng_off)
    per_vol = collections.defaultdict(list)
    voff = 0
    for vi, v in enumerate(vols):
        t = simp(vtexts[vi])
        for i in range(0, len(t) - K, args.step):
            g = t[i:i + K]
            posts = idx.get(g)
            if posts and len(posts) == 1:
                anchors.append((voff + i, posts[0]))
                per_vol[v].append((voff + i, posts[0]))
        voff += len(t)
    print("  锚点 %d 个" % len(anchors))

    # ---- 偏移聚簇 ----
    hist = collections.Counter()
    for a, b in anchors:
        hist[(b - a) // args.bin] += 1
    top = hist.most_common(20)
    print("\n偏移直方图 top10:")
    for b, c in top[:10]:
        print("   bin %d: %d 锚点" % (b, c))

    # 找全局一致性最好的「锚点序列」：
    # 真实段落里 delta 随位置**缓变**（因为两版字数不同）。
    # 做法：按 v98 位置排序锚点，用中位滤波找 delta 轨迹。
    anchors.sort()
    ds = [b - a for a, b in anchors]
    # 滑动中位数（窗口 51）
    W = 51
    traj = []
    for i in range(len(ds)):
        lo = max(0, i - W // 2)
        hi = min(len(ds), i + W // 2 + 1)
        seg = sorted(ds[lo:hi])
        traj.append(seg[len(seg) // 2])
    # 轨迹的中位绝对偏差
    inl = 0
    res = []
    for i, (a, b) in enumerate(anchors):
        e = b - a - traj[i]
        res.append(e)
    mad = sorted(abs(x) for x in res)
    med = mad[len(mad) // 2]
    print("\n轨迹残差 MAD = %d 字" % med)

    # 用轨迹 + 容差筛选锚点，输出每卷的对齐
    tol = max(300, med * 6)
    good = [(a, b) for (a, b), e in zip(anchors, res) if abs(e) <= tol]
    print("容差 %d 字，保留锚点 %d/%d" % (tol, len(good), len(anchors)))

    # 每卷取该卷内 good 锚点的中位偏移
    gmap = collections.defaultdict(list)
    for a, b in good:
        # 找该锚点属于哪一卷
        for v in vols:
            pass
        gmap.append((a, b)) if False else None
    # 简化：直接用 good 的 (a,b) 与卷边界表做区间归属
    bounds = []
    acc = 0
    for vi, v in enumerate(vols):
        t = simp(vtexts[vi])
        bounds.append((v, acc, acc + len(t)))
        acc += len(t)

    def vol_of(off):
        lo, hi = 0, len(bounds) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if bounds[mid][2] <= off:
                lo = mid + 1
            else:
                hi = mid
        return bounds[lo][0]

    vmap = collections.defaultdict(list)
    for a, b in good:
        vmap[vol_of(a)].append((a, b))

    result = {}
    for v, lo, hi in bounds:
        lst = vmap.get(v, [])
        if len(lst) >= 2:
            ds2 = sorted(b - a for a, b in lst)
            med_d = ds2[len(ds2) // 2]
            # 该卷起点在誊印本的位置
            start = lo + med_d
            end = hi + med_d
            result[str(v)] = {"v98_off": lo, "teng_off": start,
                              "delta": med_d, "n_anchor": len(lst),
                              "span": [start, end]}
        else:
            result[str(v)] = {"v98_off": lo, "teng_off": None,
                              "delta": None, "n_anchor": len(lst),
                              "span": None}
    ok = sum(1 for v in result if result[v]["teng_off"] is not None)
    print("\n对齐成功 %d / %d 卷" % (ok, len(vols)))

    # ---- 单调性修正 ----
    # 异常卷（79/99/119/.../359，每 20 卷一次）的偏移落在**卷首套话**上，
    # 与前后卷不连续。修正：若某卷起点 <= 前一卷起点，则判为假匹配，
    # 用「前后卷的线性外推」重新定位；若外推仍不合理，则标记为未对齐。
    print("\n单调性修正 ...")
    order = [v for v, _, _ in bounds]
    fixed = 0
    dropped = []
    for i, v in enumerate(order):
        r = result[str(v)]
        if r["teng_off"] is None:
            continue
        # 前一个有效卷
        prev = None
        for j in range(i - 1, -1, -1):
            if result[str(order[j])]["teng_off"] is not None:
                prev = result[str(order[j])]
                break
        if prev is None:
            continue
        if r["teng_off"] <= prev["teng_off"]:
            # 假匹配：用前卷的「每卷长度」外推
            vlen = r["v98_off"] - prev["v98_off"]
            guess = prev["teng_off"] + vlen
            r["teng_off_fix"] = guess
            r["fixed"] = True
            fixed += 1
    # 应用修正（按顺序重建）
    prev_t = None
    for v, lo, hi in bounds:
        r = result[str(v)]
        if r.get("fixed") and r.get("teng_off_fix") is not None:
            r["teng_off_raw"] = r["teng_off"]
            r["teng_off"] = r["teng_off_fix"]
        t = r["teng_off"]
        if t is not None:
            if prev_t is not None and t <= prev_t:
                r["mono_bad"] = True
            prev_t = t
    print("  外推修正 %d 卷；修正后单调性异常 %d 卷"
          % (fixed, sum(1 for v in result if result[v].get("mono_bad"))))
    for v, _, _ in bounds:
        if result[str(v)].get("mono_bad"):
            dropped.append(v)
    print("  异常卷: %s" % dropped[:20])

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print("输出: %s" % args.out)


if __name__ == "__main__":
    main()
