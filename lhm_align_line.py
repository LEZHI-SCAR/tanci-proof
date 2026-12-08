# -*- coding: utf-8 -*-
"""《榴花梦》誊印影印本 ↔ 1998 影印排印本：**行级**对齐（v3）。

为什么必须放弃字符级 DP
------------------------
前两版都栽在同一个地方，实测记录：

* v1（字符级 DP + 偏移直方图峰值）：20% 的卷跑飞，且峰值落在书里
  另一处重复的套话上。
* v2（字符级 DP + 让 DP 当裁判）：窗口命中上限只有 **0.318**。
  原因是**两侧的行序存在局部倒置** —— 誊印本会出现「2~3 句一组的倒序」，
  任何单调 DP（Needleman-Wunsch / 编辑距离）都无法表达这种对应。

实测证据（卷一，1998 句 → 誊印列）：
    V25→T1057  V26→T1061  V27→T1060  V29→T1064  V30→T1063  V31→T1062
    V32→T1066  V35→T1070  V38→T1072  V39→T1071 ...
T 的物理序是 1057,1058,…,1064，对应的 V 却是 25,24,28,27,26,31,30,29
—— 局部倒序，且**列与句仍然一一对应**。

v3 的对策
---------
1. **单元统一到「7 字韵句」**：1998 侧按标点切、按 7 字兜底；
   誊印侧按列。两侧的单元含义一致，比「OCR 句子」干净得多。
2. **倒置容忍的贪心走查**：维护最近若干次匹配的**偏移中位数**作先验，
   在先验 ±W 的窗口内取最佳匹配。窗口是硬约束 —— 书里重复的套话
   再像也在窗口之外。
3. **相似度用字符多重集重合率**，numpy 向量化（一次算一块），
   682K 句 × ~11 候选 ≈ 750 万次打分，分钟级跑完。
4. 配对后再做 7×7 字符级 DP，分清「OCR 讹字」与「缺字」。

输出：work/lhm_align_line/line_map.npz
      col2v : int32[n_cols]   每个誊印列对应的 1998 韵句序号（-1 = 未校）
      v2col : int32[n_verses] 每个 1998 韵句对应的誊印列序号（-1 = 缺）
      vvol  : int32[n_verses] 每个韵句所属卷
"""
import os
import re
import sys
import json
import time
import argparse
import collections

import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import lhm_align_sent as L

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_line")
HAN = re.compile(r"[一-鿿]")
PUNCT = "，。？！：；、"


# ---------------------------------------------------------------- 1998 韵句
def load_v98_verses(verbose=False):
    """-> [(vol, text, punct)]

    切分策略：
      * 行内有标点 → 按标点位置切（1998 是印刷本，标点可靠）；
      * 行长是 7 的倍数 → 按 7 字切；
      * 都不满足 → 按最接近 7 字的方式均分。
    """
    import glob
    files = sorted(glob.glob(os.path.join(L.VOLS, "v*.txt")))
    out = []
    for p in files:
        v = int(re.search(r"v(\d+)\.txt$", p).group(1))
        raw = open(p, encoding="utf-8", errors="replace").read()
        for line in raw.split("\n"):
            chars = []
            marks = []          # (位置, 标点)
            for ch in line:
                if HAN.match(ch):
                    chars.append(ch)
                elif ch in PUNCT:
                    marks.append((len(chars), ch))
            n = len(chars)
            if n == 0:
                continue
            # --- 切点 ---
            cuts = []
            if len(marks) >= 2:
                pos = [m[0] for m in marks]
                seg = [pos[0]] + [pos[i] - pos[i - 1] for i in range(1, len(pos))]
                if max(seg) - min(seg) <= 2 and 5 <= min(seg) <= 9:
                    cuts = list(pos)
            if not cuts:
                k = max(1, int(round(n / 7.0)))
                base = n // k
                rem = n % k
                cuts = []
                acc = 0
                for i in range(k):
                    acc += base + (1 if i < rem else 0)
                    cuts.append(acc)
            # --- 切句 + 配标点 ---
            start = 0
            chunk = []
            for ci, end in enumerate(cuts):
                if end <= start or end > n:
                    break
                txt = "".join(chars[start:end])
                pu = ""
                for mpos, mch in marks:
                    if mpos == end:
                        pu = mch
                chunk.append((txt, pu))
                start = end
            if start < n:
                chunk.append(("".join(chars[start:]), ""))
            # **1998 版每行末尾的韵句没有标点**（换行处断了），
            # 按弹词联体例补：联内上句「，」、下句「。」。
            for ci in range(0, len(chunk) - 1, 2):
                if not chunk[ci][1]:
                    chunk[ci] = (chunk[ci][0], "，")
                if not chunk[ci + 1][1]:
                    chunk[ci + 1] = (chunk[ci + 1][0], "。")
            if len(chunk) % 2 == 1 and not chunk[-1][1]:
                chunk[-1] = (chunk[-1][0], "，")
            for txt, pu in chunk:
                out.append((v, txt, pu))
    if verbose:
        print("  1998 韵句 %d 条" % len(out))
    return out


# ---------------------------------------------------------------- 相似度
def build_codes(seqs, sentinel, mp=None):
    """-> (code矩阵 (n, 7), 长度数组, 码表)

    mp 非空时**共用同一张码表**（否则两侧编码不可比）。
    """
    n = len(seqs)
    M = np.full((n, 7), sentinel, dtype=np.int32)
    Lg = np.zeros(n, dtype=np.int32)
    if mp is None:
        mp = {}
    for i, s in enumerate(seqs):
        Lg[i] = len(s)
        for j, ch in enumerate(s[:7]):
            c = mp.get(ch)
            if c is None:
                c = len(mp)
                mp[ch] = c
            M[i, j] = c
    return M, Lg, mp


def sim_block(VB, TB, lv, lt):
    """VB:(b,7) TB:(m,7) -> (b,m) 相似度。

    **归一化用 len(韵句)** 而不是 max(len_v, len_t)：
    誊印本 OCR 常把 2~3 个竖行**合并成一行**（如「必赐平安世兄夫人公相闻生语」，
    13 字），这一列对应 2~3 个韵句。若用 max 归一，合并列的得分只有
    6/13=0.46，会被判成「不可信」而丢掉；
    改成「韵句有多少字在列里出现」，合并列就能正确认领多个韵句。
    """
    eq = (VB[:, None, :, None] == TB[None, :, None, :])
    # 屏蔽填充位：两侧用不同哨兵时不会互相命中，但显式掩码更保险
    p = np.arange(7)
    okv = (p[None, :] < lv[:, None])[:, :, None]
    okt = (p[None, :] < lt[:, None])[:, None, :]
    eq = eq & okv[:, :, None, :] & okt[None, :, None, :]
    cnt = eq.sum(axis=(2, 3)).astype(np.float32)
    np.minimum(cnt, lv[:, None].astype(np.float32), out=cnt)
    den = np.maximum(lv[:, None], 1).astype(np.float32)
    return cnt / den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=int, default=5, help="搜索窗口半径")
    ap.add_argument("--thresh", type=float, default=0.42, help="接受阈值")
    ap.add_argument("--block", type=int, default=256)
    ap.add_argument("--out", default=OUTDIR)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--boot", type=int, default=24, help="起点的候选个数")
    ap.add_argument("--bootk", type=int, default=40, help="起点试探的句数")
    args = ap.parse_args()

    t0 = time.time()
    print("加载 ...", flush=True)
    verses = load_v98_verses(verbose=True)
    cols = L.load_teng_cols()
    if args.limit:
        verses = verses[:args.limit]
    n_v, n_c = len(verses), len(cols)
    print("  誊印列 %d，韵句 %d（%.0fs）" % (n_c, n_v, time.time() - t0),
          flush=True)

    VM, VL, vmap = build_codes([x[1] for x in verses], -1)
    # **两侧必须共用同一张码表**，否则字符编码不可比
    TM, TL, _ = build_codes([x[0] for x in cols], -2, vmap)
    print("  编码表 %d 字，编码完成（%.0fs）" % (len(vmap), time.time() - t0),
          flush=True)

    col2v = np.full(n_c, -1, dtype=np.int32)
    v2col = np.full(n_v, -1, dtype=np.int32)

    # ---------------- 起点搜索 ----------------
    print("搜索起点 ...", flush=True)
    B = args.boot
    K = args.bootk
    s0 = sim_block(VM[:K], TM[:60000], VL[:K], TL[:60000])
    cands = []
    for i in range(min(4, K)):
        row = s0[i]
        idx = np.argpartition(-row, B)[:B]
        idx = idx[np.argsort(-row[idx])]
        cands.extend([int(j) for j in idx])
    cands = sorted(set(cands))

    def walk(v_from, t_guess, kmax, collect=False):
        """从 (v_from, t_guess) 起贪心走 kmax 句。返回 (命中数, 得分和)。"""
        prior = collections.deque(maxlen=31)
        used = collections.deque()
        used_set = set()
        prior.append(t_guess - v_from)
        nacc, sc_sum = 0, 0.0
        v = v_from
        v_end = min(n_v, v_from + kmax)
        last_log = time.time()
        while v < v_end:
            b0 = v
            b1 = min(v_end, v + args.block)
            med = sorted(prior)[len(prior) // 2]
            lo = max(0, b0 + med - args.w - 12)
            hi = min(n_c, b1 + med + args.w + 12)
            if hi <= lo:
                v = b1
                continue
            S = sim_block(VM[b0:b1], TM[lo:hi], VL[b0:b1], TL[lo:hi])
            for i in range(b0, b1):
                base = i + sorted(prior)[len(prior) // 2]
                a = max(0, base - args.w - lo)
                b = min(S.shape[1], base + args.w + 1 - lo)
                if b <= a:
                    continue
                row = S[i - b0, a:b]
                k = int(np.argmax(row))
                sc = float(row[k])
                t = lo + a + k
                if sc < args.thresh:
                    continue
                if t in used_set and t not in recent:
                    # 该列已被别的韵句占用：取次优空闲列
                    alt = [(float(row[j]), lo + a + j) for j in range(len(row))
                           if (lo + a + j) not in used_set]
                    if not alt:
                        continue
                    alt.sort(reverse=True)
                    sc, t = alt[0]
                    if sc < args.thresh:
                        continue
                if collect:
                    col2v[t] = i
                    v2col[i] = t
                prior.append(t - i)
                used.append(t)
                used_set.add(t)
                recent = t if t == recent else (t if t == recent2 else -1)
                recent2 = t
                if len(used) > 96:
                    used_set.discard(used.popleft())
                nacc += 1
                sc_sum += sc
            v = b1
            if collect and time.time() - last_log > 60:
                last_log = time.time()
                print("  句 %d/%d（命中 %d，偏移中位 %d，用时 %.0fs）"
                      % (v, n_v, nacc, sorted(prior)[len(prior) // 2],
                         time.time() - t0), flush=True)
        return nacc, sc_sum

    best_start, best_score = None, -1.0
    for st in cands:
        nacc, sc_sum = walk(0, st, K)
        score = nacc + sc_sum * 0.1
        if score > best_score:
            best_score, best_start = score, st
    print("  起点候选 %d 个，最佳 T=%d（试走命中 %d 句）"
          % (len(cands), best_start, walk(0, best_start, K)[0]), flush=True)

    # ---------------- 正式走查 ----------------
    print("正式走查 ...", flush=True)
    nacc, sc_sum = walk(0, best_start, n_v, collect=True)

    os.makedirs(args.out, exist_ok=True)
    vvol = np.array([x[0] for x in verses], dtype=np.int32)
    np.savez_compressed(os.path.join(args.out, "line_map.npz"),
                        col2v=col2v, v2col=v2col, vvol=vvol)
    print("命中 %d / %d 句（%.1f%%），列覆盖 %d / %d（%.1f%%），用时 %.0fs"
          % (nacc, n_v, 100.0 * nacc / max(1, n_v),
             int((col2v >= 0).sum()), n_c,
             100.0 * (col2v >= 0).sum() / max(1, n_c), time.time() - t0))


if __name__ == "__main__":
    main()
