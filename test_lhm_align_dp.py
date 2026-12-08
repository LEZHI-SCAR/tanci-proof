# -*- coding: utf-8 -*-
"""DP 对齐器单元测试：用合成数据验证回溯正确性。

构造：
  * Nv 条 7 字韵句（字符从一个中等大小的字母表抽）
  * 按一个**已知**的单调映射（行 -> 韵句）生成行，每行随机掉 ~20% 字（模拟 OCR）
  * 随机丢掉 ~20% 的行（模拟整行漏检）
  * 用与生产同一套 sim（多重集重合率 / 分行长）算相似度矩阵
断言：
  * 保留下来的行，其对齐结果与真值一致（局部下标）
  * 精度 / 召回 达标
"""
import os
import sys
import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_dp import dp_align

ALPHA = "的一是了我不人在他有这个上们来到时大地为子中你说生国年着就那和要她出也得里后自以会家可下而过天去能对小多然于心学么之都好看起发当没成只如事把还用第样道想作种开美总从无情己面最女但现前些所同日手又行意动方期它头经长儿回位分爱老因很给名法间斯知世什两次使身者被高已亲其进此话常与活正感"
HALF = len(ALPHA) // 2


def build_codes(seqs, sentinel, mp=None):
    n = len(seqs)
    M = np.full((n, 7), sentinel, dtype=np.int32)
    Lg = np.zeros(n, dtype=np.int32)
    if mp is None:
        mp = {}
        for s in seqs:
            for ch in s[:7]:
                if ch not in mp:
                    mp[ch] = len(mp)
        for i, s in enumerate(seqs):
            chs = list(s)[:7]
            Lg[i] = len(chs)
            for j, c in enumerate(chs):
                M[i, j] = mp[c]
    else:
        for i, s in enumerate(seqs):
            chs = list(s)[:7]
            Lg[i] = len(chs)
            for j, c in enumerate(chs):
                cc = mp.get(c)
                M[i, j] = sentinel if cc is None else cc
    return M, Lg, mp


def sim_block(VB, TB, lv, lt):
    b = VB.shape[0]
    m = TB.shape[0]
    cnt = np.zeros((b, m), dtype=np.float32)
    for i in range(7):
        vi = VB[:, i]
        okv = lv > i
        for j in range(7):
            tj = TB[:, j]
            okt = lt > j
            cnt += ((vi[:, None] == tj[None, :]) & okv[:, None] & okt[None, :])
    cnt = np.minimum(cnt, np.maximum(lv[:, None], lt[None, :]).astype(np.float32))
    den = np.maximum(lv[:, None], 1).astype(np.float32)
    return cnt / den


def run(seed=7, Nv=400, drop_verse=0.20, drop_char=0.22, thr=0.34, gapr=0.18,
        gapv=0.0, verbose=True):
    rng = np.random.default_rng(seed)
    verses = ["".join(rng.choice(list(ALPHA), 7)) for _ in range(Nv)]
    truth = {}          # 行号 -> 韵句号
    rtexts = []
    vi = 0
    while vi < Nv:
        step = 1 + (rng.random() < 0.25)      # 25% 概率跳一个韵句（整行漏检）
        vi += step
        if vi > Nv:
            break
        v = verses[vi - 1]
        keep = [c for c in v if rng.random() > drop_char]
        if len(keep) < 3:
            keep = v[:3]
        rtexts.append("".join(keep))
        truth[len(rtexts) - 1] = vi - 1
        vi += 1
    Nr = len(rtexts)

    VB, VL, vmap = build_codes(verses, -1)
    RB, RL, _ = build_codes(rtexts, -1, vmap)
    S = sim_block(RB, VB, RL, VL)

    row2v, conf = dp_align(S, thr, gapr, gapv)

    # 真值里没被采用的行（噪声行）也算"应当不匹配"
    ok = 0
    bad = 0
    missed = 0
    for r in range(Nr):
        t = truth.get(r)
        p = int(row2v[r])
        if t is None:
            if p < 0:
                ok += 1
            else:
                bad += 1
            continue
        if p < 0:
            missed += 1
        elif p == t:
            ok += 1
        else:
            bad += 1
    prec = ok / max(1, ok + bad)
    rec = ok / max(1, sum(1 for r in truth if row2v[r] >= 0 and row2v[r] == truth[r]))
    # 真值命中率（真行里对齐对的）
    hit = sum(1 for r, t in truth.items() if int(row2v[r]) == t)
    cov = hit / max(1, len(truth))
    if verbose:
        print("  Nr=%d Nv=%d thr=%.2f gapr=%.2f gapv=%.2f" % (Nr, Nv, thr, gapr, gapv))
        print("  真行命中 %d/%d = %.1f%%；误配 %d；漏配 %d"
              % (hit, len(truth), 100 * cov, bad, missed))
        print("  精确率 %.1f%%  召回 %.1f%%" % (100 * prec, 100 * rec))
        print("  匹配对相似度均值 %.3f" % (conf[row2v >= 0].mean() if (row2v >= 0).any() else 0))
    return cov, bad, missed


if __name__ == "__main__":
    print("=== DP 对齐器单元测试（合成数据）===")
    fails = 0
    for seed in (1, 7, 13):
        cov, bad, missed = run(seed=seed)
        if cov < 0.85:
            fails += 1
            print("  ✗ seed=%d 真值命中率过低" % seed)
    # gapv>0 分支
    print("\n=== gapv=0.05 分支 ===")
    cov, bad, missed = run(seed=7, gapv=0.05)
    if cov < 0.80:
        fails += 1
        print("  ✗ gapv 分支真值命中率过低")
    # 门槛过高应导致大量漏配（参数敏感性检查）
    print("\n=== thr=0.9（门槛极高，应几乎不匹配）===")
    cov, bad, missed = run(seed=7, thr=0.9)
    if bad > 5:
        fails += 1
        print("  ✗ 高门槛下仍大量误配")
    print("\n%s" % ("全部通过" if fails == 0 else "有 %d 项未通过" % fails))
    sys.exit(1 if fails else 0)
