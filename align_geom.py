"""几何单元与 OCR 文本的精确对齐。

问题：几何给出的是「墨迹段」序列，OCR 给的是「字符」序列，两者数量不等
（一个字可能裂成多个墨迹段，如「川」「八」；也可能多段合并）。

方法：DP 对齐
  - 把 OCR 字符序列切分成连续段，每段对应一个墨迹段（或多个）
  - 代价：字符段的实际像素宽度应接近「标准字宽」= 总宽/字符数
  - 几何单元边界优先在段边界处对齐

输出：每个几何单元对应的字符子串。
"""
import numpy as np


def align_units(runs, units, text, total_w):
    """runs: [(x0,x1)] 墨迹段；units: [(a,b)] 段索引区间；text: OCR 字符串
    返回与 units 等长的字符子串列表。"""
    if not units:
        return []
    chars = [c for c in text if not c.isspace()]
    n = len(chars)
    if n == 0:
        return [""] * len(units)
    # 每个墨迹段作为 DP 的列；每个字符分配 1..K 个段
    n_run = len(runs)
    # 标准字宽：整条栏里字符平均占据的像素宽度
    pitch = total_w / n
    INF = float("inf")
    # f[i][j]: 前 i 个字符恰好覆盖前 j 个墨迹段的最小代价
    f = np.full((n + 1, n_run + 1), INF, dtype=np.float64)
    bk = np.zeros((n + 1, n_run + 1), dtype=np.int32)
    f[0, 0] = 0.0
    for i in range(n):
        for j in range(n_run):
            if f[i, j] == INF:
                continue
            for k in range(1, 4):   # 一个字符占 1..3 个墨迹段
                jj = j + k
                if jj > n_run:
                    break
                w = runs[jj - 1][1] - runs[j][0]
                cost = f[i, j] + (w / pitch - 1.0) ** 2
                # 轻微惩罚：字数少的段倾向于少分墨迹
                if cost < f[i + 1, jj]:
                    f[i + 1, jj] = cost
                    bk[i + 1, jj] = j
    # 允许尾部剩余段未被分配
    best_j, best_v = n_run, INF
    for j in range(n_run + 1):
        if f[n, j] < best_v:
            best_v, best_j = f[n, j], j
    if best_v == INF:
        # 退化为按比例
        sizes = [b - a for a, b in units]
        tot = sum(sizes) or 1
        out, pos = [], 0
        for i, s in enumerate(sizes):
            if i == len(units) - 1:
                out.append("".join(chars[pos:]))
            else:
                cnt = max(1, int(round(n * s / tot)))
                out.append("".join(chars[pos:pos + cnt]))
                pos += cnt
        return out
    # 回溯：得到每个字符覆盖的段区间
    seg_of_char = [None] * n
    j = best_j
    for i in range(n, 0, -1):
        pj = int(bk[i, j])
        seg_of_char[i - 1] = (pj, j)
        j = pj
    # 按几何单元聚合
    out = []
    for (a, b) in units:
        buf = []
        for i in range(n):
            s, e = seg_of_char[i]
            if s is None:
                continue
            # 字符所属段与单元有交集即计入
            if s < b and e > a:
                buf.append(chars[i])
        out.append("".join(buf))
    return out
