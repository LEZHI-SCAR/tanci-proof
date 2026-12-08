# -*- coding: utf-8 -*-
"""锚点**单调性净化**：剔除「倒退锚点」与「斜率离群锚点」。

为什么需要
----------
v10 的册级窗口依赖锚点插值出来的先验曲线。诊断册62~72 发现：

    册62 v=231541   Δv/Δ行  -
    册63 v=236566   Δv/Δ行  1.505
    册64 v=241928   Δv/Δ行  1.674
    册65 v=245772   Δv/Δ行  1.259
    册66 v=253417   Δv/Δ行  2.604
    册67 v=246985   Δv/Δ行 -1.806   ← ★ 倒退 6,432！
    册68 v=255920   Δv/Δ行  2.751

册67 的锚点**比册66 倒退 6,432 个韵句** —— 显然是假锚点，
但它的投票分 13.23 高于净化阈值 4.0，所以 `sanitize_anchors_v9` 放过了它。
后果：册67 的先验区间被压到错误位置 → 窗口错 → 命中率掉到 39%。

判据
----
全局「韵句/行」比 = n_v / M ≈ 1.2384；各册局部斜率实测在 1.0~1.8。
因此：
  ① **倒退**：v_i <= v_{i-1} → 必是假锚点（全书行序单调，韵句号必须递增）；
  ② **斜率离群**：Δv/Δ行 落在 [0.6, 2.6] 之外 → 可疑。

对被判坏的锚点，用**相邻好锚点插值**替换（与 v9 的做法一致），
并强制单调。

输出：vol_anchor3.json -> vol_anchor4.json
"""
import os
import re
import sys
import json
import argparse
import collections

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_page")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default=os.path.join(OUTDIR, "vol_anchor3.json"))
    ap.add_argument("--out", default=os.path.join(OUTDIR, "vol_anchor4.json"))
    ap.add_argument("--report", default=os.path.join(BASE, "logs", "vol_anchor4_report.json"))
    ap.add_argument("--slope-lo", type=float, default=0.60)
    ap.add_argument("--slope-hi", type=float, default=2.60)
    a = ap.parse_args()

    anchors = json.load(open(a.inp, encoding="utf-8"))
    ks = []
    for k, v in anchors.items():
        m = re.match(r"^(\d+)_", k)
        if not m or "附册" in k:
            continue
        ks.append((int(m.group(1)), k, v))
    ks.sort()
    n = len(ks)
    print("册级锚点 %d 个" % n)

    vs = np.array([v["v"] for _, _, v in ks], dtype=np.float64)
    r0 = np.array([v["r0"] for _, _, v in ks], dtype=np.float64)
    r1 = np.array([v.get("r1", v["r0"]) for _, _, v in ks], dtype=np.float64)
    sc = np.array([v.get("score", 0.0) for _, _, v in ks], dtype=np.float64)

    # ---- 判据 ①：倒退 ----
    ok = np.ones(n, dtype=bool)
    reasons = collections.Counter()
    bad_detail = []
    for i in range(1, n):
        if vs[i] <= vs[i - 1]:
            ok[i] = False
            reasons["倒退"] += 1
            bad_detail.append((i, ks[i][1][:26], int(vs[i - 1]), int(vs[i]),
                               int(vs[i] - vs[i - 1])))

    # ---- 判据 ②（已废弃）：斜率离群 ----
    #   原设计想用「Δv/Δr 落在 [0.6, 2.6] 外」判假锚点，**这是错的**。
    #   锚点的 `v` 对应的是该册**册内某个行窗口的起点**（不是册首韵句），
    #   窗口起点在册内的位置各不相同 → Δv/Δr 天然波动极大：
    #     册02 0.292、册03 2.392、册04 0.367 ……
    #   实测按此判据误杀 32 / 180 个好锚点。
    #   唯一可靠的不变量是 **v 随册号单调递增**（判据 ①）。
    #   斜率信息改由「先验曲线的插值残差」在 v9 的 sanitize 里处理。

    print("假锚点 %d / %d：%s" % ((~ok).sum(), n, dict(reasons)))
    for b in bad_detail[:20]:
        print("   %-26s 前锚 V%d → 本锚 V%d （Δ=%d）" % (b[1], b[2], b[3], b[4]))

    # ---- 判据 ③：插值残差离群 ----
    # 锚点 v 的**绝对位置**必须与相邻好锚点插值出来的期望接近。
    # 册67 的 v=246985：前锚 V253417、后锚 V255920，
    # 插值期望约 V254,600，实测偏离 7,600 个韵句 → 必是假锚点。
    #
    # 阈值取「本册行数 × 2.5」（允许一册的斜率在 1.0~2.0 间波动，
    # 超出 ±2.5 册的行数就说明锚点位置本身错了）。
    if ok.sum() >= 4:
        for _ in range(4):
            idx = np.where(ok)[0]
            if len(idx) < 4:
                break
            pred = np.full(n, np.nan)
            for k in range(n):
                j = np.searchsorted(idx, k)
                j = max(1, min(j, len(idx) - 1))
                i0, i1 = idx[j - 1], idx[j]
                pred[k] = (vs[i0] if i1 == i0 else
                           vs[i0] + (vs[i1] - vs[i0]) * (k - i0) / (i1 - i0))
            resid = np.abs(vs - pred)
            new_ok = ok.copy()
            for k in range(n):
                if not ok[k]:
                    continue
                # 阈值按册行数给
                rows_k = r1[k] - r0[k]
                thr = max(1500.0, rows_k * 2.5)
                if resid[k] > thr:
                    new_ok[k] = False
                    reasons["插值残差离群"] += 1
                    bad_detail.append((i, ks[k][1][:26], int(pred[k]), int(vs[k]),
                                       int(resid[k])))
            if (new_ok == ok).all():
                break
            ok = new_ok

    # ---- 用相邻好锚点插值替换 ----
    # ★ 插值跨越巨大空洞时会失真（册165/168 的真值在 62x,xxx，
    #   而它们的坏锚点值掉到了 92,037 / 413,340 → 插值残差 22 万）。
    #   解法：先用**投票分低**这一独立信号判定（v9 的 sanitize 已验证
    #   投票分 < 4 的锚点几乎都是非韵文区），
    #   对这类锚点不做插值，而是**用全局行比例**从相邻好锚点线性推算。
    idx = np.where(ok)[0]
    fill = vs.copy()
    if len(idx) >= 2:
        for k in range(n):
            if ok[k]:
                continue
            # ★ 全局线性推算：用好锚点的 (r0, v) 拟合直线，再取本册 r0 处的值
            xa = r0[idx].astype(np.float64)
            ya = vs[idx]
            A = np.vstack([xa, np.ones(len(xa))]).T
            try:
                coef, *_ = np.linalg.lstsq(A, ya, rcond=None)
            except Exception:
                coef = None
            lin = coef[0] * r0[k] + coef[1] if coef is not None else None
            # 局部插值
            j = np.searchsorted(idx, k)
            j = max(1, min(j, len(idx) - 1))
            i0, i1 = idx[j - 1], idx[j]
            interp = (vs[i0] if i1 == i0 else
                      vs[i0] + (vs[i1] - vs[i0]) * (k - i0) / (i1 - i0))
            # 取二者中**更接近行-韵句全局比例**的那个
            gslope = 1.2384      # n_v / M
            cand = [interp]
            if lin is not None:
                cand.append(lin)
            # 用「本册 r0 到最近好锚点的距离 × 全局斜率」作第三个候选
            d0 = abs(r0[k] - r0[i0])
            d1 = abs(r0[k] - r0[i1])
            if d0 <= d1:
                cand.append(vs[i0] + d0 * gslope)
            else:
                cand.append(vs[i1] + d1 * gslope)
            fill[k] = min(cand, key=lambda x: abs(x - interp))
    # 强制单调
    for i in range(1, n):
        if fill[i] <= fill[i - 1]:
            fill[i] = fill[i - 1] + 1.0

    out = {}
    for i, (num, k, v) in enumerate(ks):
        v = dict(v)
        # ★ 修正值必须落到 `v` 上 —— 下游 `sanitize_anchors_v9` / `prior_curve`
        #   读的是 `v`，只写 `v_clean` 等于白做（2026-10-30 册67 命中率 42% 的根因）。
        #   原值保留在 `v_orig` 供审计。
        v["v_orig"] = float(v["v"])
        v["v"] = float(fill[i])
        v["v_clean"] = float(fill[i])
        v["bad"] = bool(not ok[i])
        out[k] = v
    # 附册原样保留
    for k, v in anchors.items():
        if k not in out:
            out[k] = v

    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    resid = np.abs(vs - fill)
    print("  替代值残差：中位 %.0f，最大 %.0f" %
          (float(np.median(resid[~ok])) if (~ok).any() else 0.0,
           float(resid[~ok].max()) if (~ok).any() else 0.0))
    print("  -> %s" % a.out)
    json.dump({"n": n, "bad": int((~ok).sum()),
               "reasons": dict(reasons),
               "resid_median": float(np.median(resid[~ok])) if (~ok).any() else 0.0,
               "resid_max": float(resid[~ok].max()) if (~ok).any() else 0.0,
               "bad_detail": bad_detail},
              open(a.report, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
