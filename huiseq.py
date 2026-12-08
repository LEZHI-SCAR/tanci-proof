# -*- coding: utf-8 -*-
"""全局回目号校正：用「全书回目号必须严格递增 + 连续」的强约束纠错。

背景：
  目录页/正文页的回目号形如「第N回」。OCR 会把数字或「回」误识，
  产生「第十二一回」(多一)、「第二十入回」(入->八)、「第三四回」等。
  单看局部无法判断对错，但用全书约束可以：
    1. 回目号序列必须**严格递增**
    2. 回目号之间应当**连续**（若缺号极大则说明该处误识）
    3. 全书总回数有上限（本书 80 回）

做法：
  收集全书所有「第N回」出现处 -> 按书页顺序排列 ->
  用 DP 找「使总不一致代价最小」的整数序列 ->
  回写为「第X回」。

代价函数：
    - 与 OCR 原值不同的代价：1（轻微）
    - 破坏严格递增：重罚
    - 破坏连续（差值>1）：中等惩罚
    - 与前后一致（差值==1）：奖励
"""
import os, sys, json, re, argparse
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import huifix

RE_HUI = re.compile(r"第([0-9一二三四五六七八九十百零〇两]+)回")
MAX_HUI = 120          # 回目号上限（本书 80 回，留余量）
COST_DIFF = 1.0        # 改动原值的代价
COST_NONMONO = 50.0    # 破坏递增
COST_GAP = 3.0         # 缺号
COST_STEP1 = -1.0      # 连续（+1）奖励


def collect(page_units):
    """page_units: [(page_no, [(text, punct), ...]), ...]
    返回 [(page_no, unit_idx, char_pos, orig_text, digits, value)]
    """
    hits = []
    for page_no, units in page_units:
        for ui, (text, _) in enumerate(units):
            for m in RE_HUI.finditer(text):
                digits = m.group(1)
                hits.append((page_no, ui, m.start(), m.group(0), digits,
                             huifix.cn_to_int(digits)))
    return hits


def dp_correct(hits):
    """用 DP 求最优回目号序列，返回 [(idx, new_value), ...] 只含被改动的。"""
    n = len(hits)
    if n == 0:
        return []
    vals = [h[5] for h in hits]
    # 候选值：原值及其形近变体（±1、±2、±10、以及 DIGIT_FIX 展开）
    cands = []
    for h in hits:
        s = set()
        v = h[5]
        if v is not None:
            s.update([v, v + 1, v - 1, v + 2, v - 2, v + 10, v - 10,
                      v + 11, v - 11])
        s.update(range(1, MAX_HUI + 1))
        s = [x for x in s if 1 <= x <= MAX_HUI]
        cands.append(sorted(s))
    # 限制每点的候选数：原值附近 + 一小批，避免 DP 爆炸
    trimmed = []
    for h, cs in zip(hits, cands):
        v = h[5]
        if v is not None:
            near = [x for x in cs if abs(x - v) <= 12]
            trimmed.append(near if near else cs[:5])
        else:
            trimmed.append(cs[:5])
    # DP
    NEG = float("-inf")
    dp = [dict() for _ in range(n)]
    bk = [dict() for _ in range(n)]
    for i, cs in enumerate(trimmed):
        for c in cs:
            base = 0.0 if (vals[i] is not None and c == vals[i]) else COST_DIFF
            if i == 0:
                dp[0][c] = base
                bk[0][c] = None
            else:
                best = NEG; bestp = None
                for p, sc in dp[i - 1].items():
                    if p >= c:
                        continue
                    cost = sc + base
                    if p == c - 1:
                        cost += COST_STEP1
                    elif c - p > 1:
                        cost += COST_GAP * min(c - p - 1, 5)
                    if cost > best:
                        best = cost; bestp = p
                if bestp is not None:
                    dp[i][c] = best
                    bk[i][c] = bestp
    # 回溯
    if not dp[n - 1]:
        return []
    end = max(dp[n - 1], key=lambda k: dp[n - 1][k])
    seq = [0] * n
    cur = end
    for i in range(n - 1, -1, -1):
        seq[i] = cur
        cur = bk[i][cur]
    out = []
    for i, h in enumerate(hits):
        if vals[i] is None or seq[i] != vals[i]:
            out.append((i, seq[i]))
    return out, seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", default=None, help="中间 JSON：每页单元列表")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if not args.pages:
        print("需要 --pages 中间文件")
        return


if __name__ == "__main__":
    main()
