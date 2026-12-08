# -*- coding: utf-8 -*-
"""《玉釧緣》刻本栏内**字符边界 DP 切分**。

★ 问题
  `_cells` 是 FFT 等距网格，与真实字形边界**错位约半个字**
  ⇒ 按格带裁出来是残字（dc=站 的图只剩上半截）。

★ 做法
  已知每个字符对应的**格带**（CTC 时间轴重建的映射，位置可靠），
  但格带的**边界**不可靠。 ⇒ 在每个字符的先验窗口
  [aa-0.7p, bb+0.7p]（p = 格带中位高）内，
  用 DP 选一组**单调递增**的字符边界，
  使边界落在**墨量最低**的行上（真边界 = 字缝）。

  dp[k][b] = 字符 0..k 都切好、字符 k 的下边界在 b 时的最大得分
  得分 = Σ 边界处的"低墨"奖励 − 段长异常惩罚
"""
import numpy as np

MIN_SEG = 18          # 字符最小高度 px
WIN = 0.75            # 先验窗口 = ±WIN × 格带中位高
LONG_PEN = 0.35       # 段长超过 1.6× 中位时的惩罚系数


def ink_profile(s, ink=150, thr_ratio=0.012):
    """行墨量剖面（对栏宽归一）。"""
    W = s.shape[1]
    p = (s < ink).sum(axis=1).astype(np.float64) / max(1, W)
    return p


def segment(profile, priors, win=WIN, min_seg=MIN_SEG):
    """priors: [(aa, bb)] 每个字符的格带（按字符序）。

    返回 [(y0, y1)] 每个字符的 y 范围；失败返回 []。
    """
    M = len(priors)
    if M == 0:
        return []
    heights = [b - a for a, b in priors]
    p = float(np.median(heights)) if heights else 60.0
    p = max(20.0, p)
    H = len(profile)

    # 候选边界：每个字符下边界落在其先验窗口内
    cands = []
    for (aa, bb) in priors:
        lo = max(1, int(aa - win * p))
        hi = min(H - 1, int(bb + win * p))
        if hi < lo:
            hi = min(H - 1, lo + 1)
        cands.append(np.arange(lo, hi + 1))
    for c in cands:
        if len(c) == 0:
            return []

    # 低墨奖励：越低越好
    def score(b):
        return -profile[b]

    NEG = -1e18
    # prev: {边界 b : (得分, 上一个边界)}
    prev = {int(b): (0.0, 0) for b in cands[0]}
    bounds = []
    for k in range(M):
        cl = cands[k]
        if k == 0:
            cc = {int(b): (0.0, 0) for b in cl}
        else:
            cc = {}
            run = NEG
            run_arg = None
            idx = 0
            for b in cl:
                while idx < len(cl) and cl[idx] <= b - min_seg:
                    v = prev.get(int(cl[idx]))
                    if v is not None and v[0] > run:
                        run = v[0]
                        run_arg = int(cl[idx])
                    idx += 1
                if run <= NEG / 2:
                    continue
                seglen = b - run_arg
                pen = 0.0
                if seglen > 1.6 * p:
                    pen = LONG_PEN * (seglen - 1.6 * p)
                cc[int(b)] = (run + score(b) - pen, run_arg)
        if not cc:
            return []
        prev = cc
        bounds.append(cc)

    if not bounds:
        return []
    last = max(bounds[-1].items(), key=lambda kv: kv[1][0])
    chain = [last[0]]
    for k in range(M - 1, 0, -1):
        chain.append(bounds[k][chain[-1]][1])
    chain.reverse()          # chain[i] = 字符 i 的下边界
    segs = []
    prev_b = 0
    for i, b in enumerate(chain):
        if b - prev_b < min_seg:
            return []
        segs.append((prev_b, b))
        prev_b = b
    return segs
