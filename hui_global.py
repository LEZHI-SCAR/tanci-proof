# -*- coding: utf-8 -*-
"""回目号全局重建：用全书「严格递增 + 连续」约束，从含噪声的候选中恢复真实回目。

问题
----
影印本每页版心印有「卷X」与书名款，OCR 常把它们识成「第X回」，
于是同一回出现多次（实测第 9 回出现 12 次）。同时数字本身会误识
（十七->一七、二十二->二二、二十八->三八）。

可用的强约束
------------
1. **严格递增**：全书真回目的出现顺序必然是 1,2,3,...,N
2. **连续**：相邻真回目号相差 1（本书 40 回，无跳回）
3. **位置**：书眉在页首/页尾，真回目多在正文起始处

算法（贪心 + 回溯）
--------------------
  1. 收集全书所有「第X回」候选（含误识），按页序排列
  2. 期望值按 1,2,3,... 递增；对每个候选，考察其「当前期望值」
     及其形近变体（±1, ±2, ±10, DIGIT_FIX 展开）
  3. 用 DP 求「使总偏离最小」的整数序列
     代价：与 OCR 原值不同 +1；破坏递增 +50；不连续 +3；连续 -1
  4. 输出纠正后的回目序列
"""
import os
import config_paths as _cfg
import os, sys, re, json, collections
sys.path.insert(0, _cfg.BASE)
import huifix

RE_HUI = re.compile(r"^第([0-9一二三四五六七八九十百零两]+)回")
MAX_HUI = 60


def collect_candidates(pages, min_page=1):
    """pages: [(page_no, [unit, ...])] -> [(page_no, unit_idx, text, digits, value)]

    先用「位置 + 联句」剔除书眉误识：
      * 真回目   ：下一单元是回目联句（>= 6 字）
      * 书眉误识 : 版心「卷X」被识成「第X回」，多在页首/页尾且其后无联句
    对位置在页中（既非页首也非页尾）但无联句的候选，保留下来交给 DP 判断
    （有些真回目的联句被 OCR 并入了同一单元）。
    """
    hits = []
    for pno, units in pages:
        if pno < min_page:
            continue
        n = len(units)
        for i, u in enumerate(units):
            t = u.strip()
            m = RE_HUI.match(t)
            if not m:
                continue
            dg = m.group(1)
            nxt = units[i + 1].strip() if i + 1 < n else ""
            nxt_han = len([c for c in nxt if c not in "，。！？、；：　 \t"])
            # 相对位置：0=页首, 1=页尾
            rel = (i / (n - 1)) if n > 1 else 0.0
            has_lian = nxt_han >= 6
            is_shumei = (not has_lian) and (rel < 0.06 or rel > 0.93)
            if is_shumei:
                continue
            hits.append((pno, i, t, dg, huifix.cn_to_int(dg)))
    return hits


def _variants(digits, value):
    """生成候选数字串（含形近变体）。"""
    out = set()
    if value is not None:
        for d in (value, value + 1, value - 1, value + 2, value - 2,
                  value + 10, value - 10, value + 11, value - 11):
            if 1 <= d <= MAX_HUI:
                out.add(huifix.int_to_cn(d))
    # 形近替换展开
    for i in range(len(digits)):
        for ch in huifix.DIGIT_FIX:
            nd = digits[:i] + huifix.DIGIT_FIX[ch] + digits[i + 1:]
            if all(c in huifix.CN_NUM for c in nd):
                out.add(nd)
    return sorted(out)


def solve(hits, expect_start=1):
    """DP 求最优递增回目序列。返回 (新值列表, 改动列表)。"""
    n = len(hits)
    if n == 0:
        return [], []
    cands = []
    for h in hits:
        cs = _variants(h[3], h[4])
        cands.append(cs if cs else [h[3]])
    NEG = float("-inf")
    dp = [dict() for _ in range(n)]
    bk = [dict() for _ in range(n)]
    for i, cs in enumerate(cands):
        for c in cs:
            v = huifix.cn_to_int(c)
            if v is None or not (1 <= v <= MAX_HUI):
                continue
            base = 0.0 if (hits[i][4] == v) else 1.0
            if i == 0:
                dp[0][v] = base
                bk[0][v] = None
            else:
                best = NEG; bestp = None
                for p, sc in dp[i - 1].items():
                    if p >= v:
                        continue
                    cost = sc + base
                    if p == v - 1:
                        cost -= 1.0
                    elif v - p > 1:
                        cost += 3.0 * min(v - p - 1, 5)
                    if cost > best:
                        best = cost; bestp = p
                if bestp is not None:
                    dp[i][v] = best
                    bk[i][v] = bestp
    if not dp[n - 1]:
        return [], []
    end = max(dp[n - 1], key=lambda k: dp[n - 1][k])
    seq = [0] * n
    cur = end
    for i in range(n - 1, -1, -1):
        seq[i] = cur
        cur = bk[i][cur]
    changes = []
    for i, h in enumerate(hits):
        if h[4] != seq[i]:
            changes.append((i, seq[i]))
    return seq, changes


def solve_mono(hits, base_val=1):
    """在**已按页序排列**的候选上，求严格递增的回目序列。

    与 solve() 的区别：这里允许「跳过」候选（把某些判为书眉），
    代价改为「跳过 = 重罚」，从而在有书眉残留时仍能找到单调序列。
    """
    n = len(hits)
    if n == 0:
        return [], []
    cands = []
    for h in hits:
        cs = _variants(h[3], h[4])
        cands.append(cs if cs else [h[3]])
    NEG = float("-inf")
    # dp[i][v] = 处理完前 i+1 个候选、且第 i 个取值为 v 时的最优代价
    # 允许「跳过」：用 SKIP 状态表示该候选被丢弃
    dp = [dict() for _ in range(n)]
    bk = [dict() for _ in range(n)]
    SKIP_COST = 4.0        # 跳过一个候选的代价（书眉残留）
    for i, cs in enumerate(cands):
        for c in cs:
            v = huifix.cn_to_int(c)
            if v is None or not (1 <= v <= MAX_HUI):
                continue
            base = 0.0 if (hits[i][4] == v) else 1.0
            if i == 0:
                dp[0][v] = base
                bk[0][v] = None
            else:
                best = NEG; bestp = None
                for p, sc in dp[i - 1].items():
                    if p == 0:            # 前一个被跳过
                        cost = sc + base
                    elif p >= v:
                        continue
                    else:
                        cost = sc + base
                        if p == v - 1:
                            cost -= 1.5
                        else:
                            cost += 3.0 * min(v - p - 1, 6)
                    if cost > best:
                        best = cost; bestp = p
                if bestp is not None:
                    dp[i][v] = best
                    bk[i][v] = bestp
        # 跳过当前候选
        if i == 0:
            dp[0][0] = SKIP_COST
            bk[0][0] = None
        else:
            best = NEG; bestp = None
            for p, sc in dp[i - 1].items():
                cost = sc + SKIP_COST
                if cost > best:
                    best = cost; bestp = p
            if bestp is not None:
                dp[i][0] = best
                bk[i][0] = bestp
    if not dp[n - 1]:
        return [], []
    end = max(dp[n - 1], key=lambda k: dp[n - 1][k])
    seq = [0] * n
    cur = end
    for i in range(n - 1, -1, -1):
        seq[i] = cur
        cur = bk[i][cur]
    changes = []
    for i, h in enumerate(hits):
        if seq[i] == 0:
            changes.append((i, None))          # 标记为「丢弃」
        elif h[4] != seq[i]:
            changes.append((i, seq[i]))
    return seq, changes


def main():
    base = json.load(open(os.path.join(_cfg.BASE, r"work\book_base.json"),
                          encoding="utf-8"))
    pages = [(p["p"], p["u"]) for p in base["pages"]]
    # 正文回目：排除目录页（目录页单独处理）
    hits = collect_candidates(pages, min_page=12)
    print("正文候选「第X回」: %d 个" % len(hits))
    seq, changes = solve_mono(hits)
    kept = [(hits[i], v) for i, v in enumerate(seq) if v]
    print("保留为真回目: %d 个" % len(kept))
    for (pno, ui, t, dg, ov), v in kept:
        flag = "" if ov == v else "   <== 纠正 %s" % dg
        print("   p%-5d %-12s -> 第%s回%s" % (pno, t, huifix.int_to_cn(v), flag))
    vals = [v for _, v in kept]
    c = collections.Counter(vals)
    print("\n范围 %d~%d" % (min(vals), max(vals)))
    print("缺号:", [i for i in range(1, max(vals) + 1) if i not in set(vals)])
    print("重复:", {k: n for k, n in c.items() if n > 1})


if __name__ == "__main__":
    main()
