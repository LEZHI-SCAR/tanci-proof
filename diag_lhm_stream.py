# -*- coding: utf-8 -*-
"""页级全流比对：判定 22% 字符差的归属。

两个候选解释：
  (A) **誊印 OCR 丢字**（真缺字，需要恢复）
  (B) **1998 侧多出内容**（序/卷首韵文/定场诗等，誊印本没有）
  (C) **誊印行被错切**（内容都在，只是行的边界切错 → 可重切修复）

做法：取 誊印连续若干页 → 拼成**字符流**（记行边界）；
      取 1998 对应韵句区间 → 拼成字符流；
      做字符级全局对齐，统计：
        · 誊印侧 deletion（1998 有、誊印无）的**位置分布**：
          落在行首/行尾/行中？
        · 若删除集中在行边界 → 属 (C)，可重切；
        · 若均匀散布在行中 → 属 (A)，是真丢字。
"""
import os, re, sys, json, collections
sys.stdout.reconfigure(encoding="utf-8")
BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

import numpy as np
from lhm_align_dp import load_rows
from lhm_align_line import load_v98_verses

HAN = re.compile(r"[\u3400-\u9fff]")

# ---- 字符级全局对齐（Needleman-Wunsch，带仿射间隙）----
def align_stream(A, B):
    """A,B 等长字符串 → 对齐操作序列。返回 (ops, score)
       ops: list of ('M',i,j) 同字 / ('X',i,j) 异字 / ('D',j) B有A无 / ('I',i) A有B无
    """
    n, m = len(A), len(B)
    NEG = -1e18
    F = np.full((n + 1, m + 1), NEG, dtype=np.float32)
    P = np.zeros((n + 1, m + 1), dtype=np.int8)
    F[0, 0] = 0.0
    F[0, 1:] = np.arange(1, m + 1, dtype=np.float32) * -2.0
    F[1:, 0] = np.arange(1, n + 1, dtype=np.float32) * -2.0
    sc = np.where(np.array(list(A))[:, None] == np.array(list(B))[None, :],
                  2.0, -1.0).astype(np.float32)
    for i in range(1, n + 1):
        d = F[i - 1, :-1] + sc[i - 1]
        u = F[i - 1, 1:] - 2.0
        l = F[i, :-1] - 2.0
        best = np.maximum(d, np.maximum(u, l))
        F[i, 1:] = best
        p = np.where(d >= best, 0, np.where(u >= best, 1, 2))
        P[i, 1:] = p
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and P[i, j] == 0:
            ops.append(("M" if A[i - 1] == B[j - 1] else "X", i - 1, j - 1))
            i -= 1; j -= 1
        elif i > 0 and (j == 0 or P[i, j] == 1):
            ops.append(("I", i - 1, -1)); i -= 1
        else:
            ops.append(("D", -1, j - 1)); j -= 1
    ops.reverse()
    return ops, float(F[n, m])


def main():
    base = json.load(open(os.path.join(BASE, "work", "lhm_teng_base3.json"), encoding="utf-8"))
    pages = base["pages"]
    rows = load_rows(pages)
    rowidx = {}
    for i, (h, pi, li) in enumerate(rows):
        rowidx[(pi, li)] = i
    rows_by_pi = collections.defaultdict(list)
    for i, (h, pi, li) in enumerate(rows):
        rows_by_pi[pi].append(i)
    first_row = lambda pi: rows_by_pi[pi][0]
    last_row = lambda pi: rows_by_pi[pi][-1]

    # 用 v8 对齐表找**有对齐**的行区间（序部分未对齐）
    z = np.load(os.path.join(BASE, "work", "lhm_align_page", "line_map8.npz"))
    row2v = z["row2v"]
    hit = np.where(row2v >= 0)[0]
    # 找册01 的对齐行（行号 < 册01 末尾）
    b1 = max(i for i, (h, pi, li) in enumerate(rows) if pages[pi]["f"].startswith("01_"))
    h1 = [i for i in hit if i <= b1]
    if not h1:
        print("册01 无对齐行"); return
    r0 = h1[0]
    # 取 20 页正文
    start_pi = pages[rows[r0][1]]["f"]
    sel = []
    pi = rows[r0][1]
    while len(sel) < 20 and pi < len(pages):
        if pages[pi]["f"] == start_pi and not pages[pi].get("aux") and rows_by_pi.get(pi):
            sel.append(pi)
        pi += 1
    print("从册01 正文行 %d 起，取 %d 页" % (r0, len(sel)))
    print("取册01 前 %d 页（行 %d..%d）" % (len(sel), first_row(sel[0]), last_row(sel[-1])))
    # 誊印字符流 + 行边界
    A = []
    bounds = []          # 每行在 A 中的 [start,end)
    for pi in sel:
        pg = pages[pi]
        for li, (t, k) in enumerate(zip(pg["u"], pg["k"])):
            if k != "t":
                continue
            h = "".join(HAN.findall(t))
            if not h:
                continue
            bounds.append((len(A), len(A) + len(h)))
            A.extend(h)
    A = "".join(A)
    print("誊印字符流 %d 字，%d 行" % (len(A), len(bounds)))

    verses = load_v98_verses(verbose=True)
    vtexts = ["".join(HAN.findall(v[1])) for v in verses]

    # 用 v8 对齐表定位对应的 1998 韵句区间
    z = np.load(os.path.join(BASE, "work", "lhm_align_page", "line_map8.npz"))
    row2v = z["row2v"]
    r0 = first_row(sel[0])
    r1 = last_row(sel[-1]) + 1
    vs = row2v[r0:r1]
    vs = vs[vs >= 0]
    if len(vs) < 20:
        # 该区间对齐太少 → 用「行号比例」外推区间
        # 全书 n_v/M 比例已知，取行区间对应的韵句区间
        import numpy as _np
        allhit = row2v[row2v >= 0]
        if len(allhit) < 100:
            print("对齐表命中过少，无法取样"); return
        v_lo = int(allhit.min())
        v_hi = int(allhit.max())
        scale = (v_hi - v_lo) / float(len(row2v))
        v_lo = int(v_lo + r0 * scale)
        v_hi = int(v_lo + (r1 - r0) * scale)
        print("（对齐稀疏，按比例外推区间）")
    else:
        v_lo, v_hi = int(vs.min()), int(vs.max()) + 1
    v_lo = max(0, v_lo)
    v_hi = min(len(vtexts), max(v_lo + 1, v_hi))
    print("对应 1998 韵句区间 V%d..%d（%d 韵句，%d 字）"
          % (v_lo, v_hi, v_hi - v_lo, sum(len(vtexts[v]) for v in range(v_lo, v_hi))))
    B = "".join(vtexts[v_lo:v_hi])
    print("字符比 誊印/1998 = %.4f" % (len(A) / max(1, len(B))))

    # 字符级对齐（限长，避免 O(n^2) 过大）
    n = min(len(A), len(B))
    if n > 2500:
        A = A[:2500]; B = B[:2500]
        bounds = [b for b in bounds if b[0] < 2500]
        print("（截断到 2500 字做对齐）")
    ops, score = align_stream(A, B)
    cnt = collections.Counter(o[0] for o in ops)
    print("\n对齐结果：同字 %d，异字 %d，1998有誊印无 %d，誊印有1998无 %d"
          % (cnt["M"], cnt["X"], cnt["D"], cnt["I"]))

    # 誊印侧 deletion 位置：落在行首/行尾/行中？
    bmap = []
    for (s, e) in bounds:
        bmap.append((s, e))
    def pos_of(idx):
        for s, e in bmap:
            if s <= idx < e:
                return idx - s, e - idx     # 距行首, 距行尾
        return -1, -1

    dpos = []
    for op in ops:
        if op[0] == "D":
            j = op[2]
            dpos.append(j)
    # 1998 侧被删的位置对应到 A 的最近邻
    print("\n1998 侧 deletion 的**相对位置**（0=行首, 越大越靠行尾）：")
    # 换成：找出每个 B 位置对应 A 位置（通过 ops 累积）
    apos_of_b = {}
    ai = 0
    for op in ops:
        if op[0] in ("M", "X"):
            apos_of_b[op[2]] = op[1]
            ai = op[1] + 1
        elif op[0] == "D":
            apos_of_b[op[2]] = ai
        elif op[0] == "I":
            ai = op[1] + 1
    rel = []
    for j in dpos:
        a = apos_of_b.get(j, -1)
        if a < 0:
            continue
        # 找所属行
        for (s, e) in bmap:
            if s <= a < e:
                rel.append(min(a - s, e - 1 - a))
                break
    if rel:
        rc = collections.Counter(rel)
        print("  距行首/行尾距离分布（0 = 紧贴行边界）：")
        for k in sorted(rc)[:8]:
            print("     距边界 %d 字: %4d (%.1f%%)" % (k, rc[k], 100.0 * rc[k] / len(rel)))


if __name__ == "__main__":
    main()
