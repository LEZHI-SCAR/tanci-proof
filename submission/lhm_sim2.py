# -*- coding: utf-8 -*-
"""**位移对齐相似度**（保序、且不重复计数）—— 取代旧的位置对计数。

三个口径的对比
--------------
| 口径 | 公式 | 问题 |
|---|---|---|
| 旧 `sim_block` | `cnt = Σ_i Σ_j [VB[i]==TB[j]]` | **不是二部匹配**：一个行字符可对上多个同字韵句位 ⇒ 虚高分 |
| 位置带 `sim_block_band` | `cnt = Σ_i [∃j: \\|j−i\\|≤W 且字符同]` | 带内**不保序** ⇒ 「姐笑言」vs「笑言姐姐莫生嗔」判 1.000 |
| **位移对齐（本模块）** | `cnt = max_{d∈[−W,W]} Σ_i [VB[i]==TB[i+d]]` | 既保序、又不重复计数 |

位移对齐的语义：把行整体平移 d 格后与韵句逐位比对，取**最优平移**下的命中数。
每个行位只对应**唯一一个**韵句位 ⇒ 既无重复计数，又保序。

实测（`「行」 vs 「韵句」`）：

```
况执姐       vs 况有翠华大姐姐   旧 1.000  带 0.333  位移 0.333 ✓
查询娇女法回 vs 查询娇女法场回   旧 1.000  带 1.000  位移 1.000 ✓
试探又才式真 vs 试探文才武略真   旧 0.667  带 0.667  位移 0.667 ✓
姐笑言       vs 笑言姐姐莫生嗔   旧 0.667  带 1.000  位移 0.667 ✓
```

W=2 覆盖 OCR 的首字脱落 / 多字（错位 1~2 格）。
"""
import numpy as np

# 8 位 popcount 查表（numpy < 2.0 无 np.bitwise_count）
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _den(lv, lt, den_mode):
    if den_mode == "geo":
        return np.sqrt(np.maximum(lv[:, None], 1).astype(np.float32)
                       * np.maximum(lt[None, :], 1).astype(np.float32))
    if den_mode == "max":
        return np.maximum(lv[:, None], lt[None, :]).astype(np.float32)
    if den_mode == "min":
        return np.minimum(lv[:, None], lt[None, :]).astype(np.float32)
    return np.maximum(lv[:, None], 1).astype(np.float32)


def sim_block_band(VB, TB, lv, lt, den_mode="min", W=2):
    """(b,7) x (m,7) -> (b,m) 相似度（**位置带**口径）。

    cnt = Σ_i [ ∃ j : |j−i| ≤ W 且 VB[i]==TB[j] ]   （每个行位至多计一次）

    ⚠️ **已证伪**（2026-10-30，v11b 全书实测）：
       带内**不保序** —— 行「姐笑言」对韵句「笑言姐姐莫生嗔」判 1.000（假满分）。
       实测全书对齐率 93.65%（低于旧口径 94.42%）、单调违例 1,103、相似度中位 0.714。
       **保留仅供历史对比**，勿再用于生产。

    正确口径见同文件的 `sim_block_shift`（位移对齐：保序 + 不重复计数）。
    """
    b = VB.shape[0]
    m = TB.shape[0]
    cnt = np.zeros((b, m), dtype=np.float32)
    for i in range(7):
        hit = np.zeros((b, m), dtype=np.float32)
        for j in range(max(0, i - W), min(7, i + W + 1)):
            hit += ((VB[:, i][:, None] == TB[:, j][None, :])
                    & (lv > i)[:, None] & (lt > j)[None, :]).astype(np.float32)
        cnt += (hit > 0).astype(np.float32)
    cnt = np.minimum(cnt, np.minimum(lv[:, None], lt[None, :]).astype(np.float32))
    return cnt / _den(lv, lt, den_mode)


def sim_block_shift(VB, TB, lv, lt, den_mode="min", W=2):
    """(b,7) x (m,7) -> (b,m) 相似度（**位移对齐**口径，★推荐）。

    cnt = max_{d ∈ [−W, W]} Σ_i [ VB[i] == TB[i+d] ]

    语义：把行整体平移 d 格后与韵句逐位比对，取**最优平移**下的命中数。
    每个行位只对应**唯一一个**韵句位 ⇒ 既无重复计数，又保序。

    W=2 覆盖 OCR 的首字脱落 / 多字（错位 1~2 格）。
    """
    b = VB.shape[0]
    m = TB.shape[0]
    cnt = np.zeros((b, m), dtype=np.float32)
    for d in range(-W, W + 1):
        s = np.zeros((b, m), dtype=np.float32)
        for i in range(7):
            j = i + d
            if j < 0 or j >= 7:
                continue
            vi = VB[:, i]
            okv = lv > i
            tj = TB[:, j]
            okt = lt > j
            s += ((vi[:, None] == tj[None, :]) & okv[:, None] & okt[None, :]).astype(np.float32)
        cnt = np.maximum(cnt, s)
    # 计数上限：两侧较短者（同一行位最多 1 分，天然满足）
    cnt = np.minimum(cnt, np.minimum(lv[:, None], lt[None, :]).astype(np.float32))
    return cnt / _den(lv, lt, den_mode)


def sim_block_lcs(VB, TB, lv, lt, den_mode="min", W=0, n_codes=None):
    """(b,7) x (m,7) -> (b,m) 相似度（**LCS 口径**，★推荐）。

    cnt = LCS(行, 韵句)  —— 最长公共子序列长度
    sim = cnt / min(lv, lt)

    为什么是 LCS
    ------------
    相似度要同时满足三条，**只有 LCS 同时满足**：

    ① **保序**：匹配的字符在两侧的先后顺序必须一致
       （位置带口径在这条上失败：「姐笑言」对「笑言姐姐莫生嗔」虚判 1.000）。
    ② **不重复计数**：一个行字符最多配一个韵句位，反之亦然
       （旧位置对口径在这条上失败：「况执姐」对「况有翠华大姐姐」虚判 1.000）。
    ③ **容错句中丢字/多字**：OCR 丢字后，残余字符的位移是**不均匀**的
       （句中丢一字 ⇒ 后续全体右移 1；句中再丢一字 ⇒ 再右移 1），
       **统一平移**（`sim_block_shift`）只吸收一处缺口，
       LCS 则天然跳过缺口、对齐剩余字符。

    分母取 `min(lv, lt)`：OCR 丢字是常态 ⇒ 行是韵句的**子序列**时
    （LCS = 行长）判 1.000，不因韵句多出的字而扣分。

    实现：**位并行 LCS**（Crochemore-Iliopoulos-Pinzon-Reid 2001）
      V = (1<<lt) - 1
      for each 行字符 c:  U = V & PM[c];  V = ((V+U) | (V-U)) & ((1<<lt)-1)
      LCS = lt - popcount(V)
    宽度必须**逐句**取 lt（韵句长 3~7 不等），否则进位会污染高位。
    7 次位运算代替 49 格 DP ⇒ 单窗口成本约为朴素 DP 的 1/4。

    W > 0 时追加**位置带**约束：行第 i 位只许匹配韵句的第 [i−W, i+W] 位。
    带约束 + 单调 = 既保序又限制散乱匹配（W=0 时不限制）。

    实测（`「行」 vs 「韵句」`，den=min，W=0）：
    ```
    况执姐       vs 况有翠华大姐姐   旧 1.000  带 0.333  位移 0.333  LCS 0.667
    查询娇女法回 vs 查询娇女法场回   旧 1.000  带 1.000  位移 0.833  LCS 1.000 ✓
    试探又才式真 vs 试探文才武略真   旧 0.667  带 0.667  位移 0.500  LCS 0.667 ✓
    姐笑言       vs 笑言姐姐莫生嗔   旧 1.000  带 1.000  位移 0.667  LCS 0.667 ✓
    ```
    （LCS 对「况执姐」给 0.667 而非 0.333 —— 韵句尾字「姐」确实对上了行末的
      「姐」，LCS 按**顺序**计数，「况…姐」是合法子序列。）
    """
    b = VB.shape[0]
    nv = TB.shape[0]
    if n_codes is None:
        mx = int(max(VB.max() if VB.size else -1, TB.max() if TB.size else -1))
        n_codes = mx + 1
    null_idx = n_codes

    # PM[c] : 对每句韵句，字符 c 出现位置的 7 位掩码（只含 j < lt 的位）
    PM = np.zeros((n_codes + 1, nv), dtype=np.uint8)
    ar = np.arange(nv)
    for j in range(7):
        ok = lt > j
        if not ok.any():
            continue
        cj = TB[ok, j]
        good = cj >= 0
        if good.any():
            PM[cj[good], ar[ok][good]] |= np.uint8(1 << j)

    maskv = ((1 << lt) - 1).astype(np.uint8)          # 逐句位宽
    V = np.broadcast_to(maskv, (b, nv)).copy()
    for i in range(7):
        rc = VB[:, i].astype(np.int64)
        okr = (lv > i) & (rc >= 0)
        rc = np.where(okr, rc, null_idx)
        M = PM[rc]                                    # (b, nv)
        if W:
            bm = 0
            for j in range(max(0, i - W), min(7, i + W + 1)):
                bm |= (1 << j)
            M = M & np.uint8(bm)
        U = V & M
        V = ((V + U) | (V - U)) & maskv
    cnt = (lt[None, :].astype(np.int32) - _POPCOUNT[V].astype(np.int32)).astype(np.float32)
    np.maximum(cnt, 0.0, out=cnt)
    cnt = np.minimum(cnt, np.minimum(lv[:, None], lt[None, :]).astype(np.float32))
    return cnt / _den(lv, lt, den_mode)


def lcs_pairs(row_codes, row_lens, cand_codes, cand_lens):
    """逐对 LCS 相似度（批量版）。

    row_codes : (B, 7)  行字符编码
    row_lens  : (B,)    行有效长度
    cand_codes: (B, K, 7)  每行 K 个候选韵句的字符编码
    cand_lens : (B, K)   每行 K 个候选韵句的有效长度

    返回 (B, K) 的 LCS 长度（未除分母）。

    与 `sim_block_lcs` 同算法，但**候选逐行不同**（重定位场景），
    故不能建整表 PM，只能逐行位位置即时构造匹配掩码。
    """
    B, K = cand_codes.shape[0], cand_codes.shape[1]
    rc = np.where((row_lens[:, None] > np.arange(7)[None, :]) & (row_codes >= 0),
                  row_codes, -1)
    cc = np.where((cand_lens[:, :, None] > np.arange(7)[None, None, :]) & (cand_codes >= 0),
                  cand_codes, -1)
    maskv = ((1 << cand_lens) - 1).astype(np.uint8)          # (B, K)
    V = maskv.copy()
    for i in range(7):
        M = np.zeros((B, K), dtype=np.uint8)
        rci = rc[:, i][:, None]
        valid = (rci >= 0) & (cc[:, :, i] >= 0)
        for j in range(7):
            eq = valid & (rci == cc[:, :, j])
            M |= (eq.astype(np.uint8) << np.uint8(j))
        U = V & M
        V = ((V + U) | (V - U)) & maskv
    return (cand_lens.astype(np.int32) - _POPCOUNT[V].astype(np.int32)).astype(np.float32)
