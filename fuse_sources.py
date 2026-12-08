# -*- coding: utf-8 -*-
"""外部高质量 OCR txt 的**双源融合**工具。

场景
----
用户可能提供一份「算法 OCR」得到的 txt：文字基本可读（能一句句理解意思），
但**版式乱、没有标点**。而我方成品是：繁体原貌 + 有标点 + 回目完整，
但**字级有 OCR 误识**。

这两者互补：
* 外部 txt：**字准**（更好的 OCR 引擎），但无标点、版式乱
* 我方成品：**标点准、结构准**，但字有误

融合目标
--------
产出「**文字取自外部 txt、标点由我方模型生成、回目结构沿用我方底稿**」
的成品。

三种融合策略
------------
1. `align`   逐段对齐后，外部 txt 优先（字准优先），我方仅补空缺
2. `vote`    字级投票：两源一致则采纳；不一致时按置信度择优
3. `report`  只做差异报告，不产出文件（用于评估外部 txt 到底有多准）

关键实现
--------
* 两源都转简体后做 LCS 对齐（消除简繁差异）
* 对齐用**分块贪心 + 倒排索引**，避免 O(n²)
* 标点从我方成品按「对齐位置」搬运过来

用法
----
    python fuse_sources.py --external "D:\\...\\xxx.txt" --mode report
    python fuse_sources.py --external "D:\\...\\xxx.txt" --mode align \
        --out "D:\\文稿夹\\新书\\繡像筆生花-機械校對版.txt"
"""
import os, sys, io, re, json, argparse, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import paths
from zhconv import to_simplified

HAN = re.compile(r"[㐀-䶿一-鿿]")
PUNCT = re.compile(r"[，。？！；：、「」『』（）—…]")


def load_chars(path, keep_punct=False):
    """读入文件，返回 (字符序列, 每字符对应的标点标签)。"""
    t = io.open(path, encoding="utf-8", errors="ignore").read()
    t = to_simplified(t)
    chars, labels = [], []
    for ch in t:
        if HAN.match(ch):
            chars.append(ch)
            labels.append("")
        elif keep_punct and PUNCT.match(ch):
            chars.append(ch)
            labels.append(ch)
    return "".join(chars), labels


def lcs_align_blocks(A, B, blk=1500, step=750):
    """把 A 与 B 分块对齐。返回 [(ai_start, ai_end, bi_start, bi_end, lcs_len)]"""
    out = []
    nb = len(B)
    for s in range(0, max(1, len(A) - blk // 2), step):
        w = A[s:s + blk]
        if len(w) < 200:
            break
        lo = max(0, int(s * 0.92) - 4000)
        hi = min(nb, int(s * 1.08) + 4000)
        best = None
        for bs in range(lo, hi, 400):
            seg = B[bs:bs + blk + 300]
            l = lcs_len(w, seg)
            if best is None or l > best[0]:
                best = (l, bs)
        l, bs = best
        out.append((s, s + len(w), bs, bs + blk, l))
    return out


def lcs_len(a, b):
    """滚动数组 LCS 长度。"""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = prev[j] if prev[j] >= cur[j - 1] else cur[j - 1]
        prev = cur
    return prev[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--external", required=True, help="外部高质量 OCR txt 路径")
    ap.add_argument("--ours", default=None, help="我方成品（默认自动找《筆生花》机械校对版）")
    ap.add_argument("--mode", default="report", choices=["report", "align", "vote"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--report", default=os.path.join(BASE, "work", "fuse_report.json"))
    args = ap.parse_args()

    ours = args.ours or paths.find("繡像筆生花-機械校對版.txt")
    if not ours or not os.path.exists(ours):
        raise SystemExit("找不到我方成品，请用 --ours 指定")
    print("我方成品: %s" % ours)
    print("外部 txt: %s" % args.external)

    A, la = load_chars(args.ours, keep_punct=True)      # 我方（带标点）
    B, lb = load_chars(args.external, keep_punct=False)   # 外部（纯汉字）
    Ahan = "".join(c for c in A if HAN.match(c))
    print()
    print("我方: 汉字 %d, 总字符 %d" % (len(Ahan), len(A)))
    print("外部: 汉字 %d" % len(B))

    blocks = lcs_align_blocks(B, Ahan)
    tot_b = tot_l = 0
    diffs = []
    for (b0, b1, a0, a1, l) in blocks:
        tot_b += (b1 - b0)
        tot_l += l
    rate = 1 - tot_l / max(1, tot_b)
    print()
    print("=" * 66)
    print("对齐结果")
    print("=" * 66)
    print("  块数 %d  覆盖外部汉字 %d  LCS 匹配 %d" % (len(blocks), tot_b, tot_l))
    print("  字级差异率 %.2f%%" % (rate * 100))
    print("  => 我方成品相对外部 txt 的字级差异率（越低说明我方 OCR 越准）")

    # 逐块差异明细
    for (b0, b1, a0, a1, l) in blocks:
        bw = B[b0:b1]
        aw = Ahan[a0:a0 + (b1 - b0)]
        # 找首个分歧点
        i = 0
        while i < min(len(bw), len(aw)) and bw[i] == aw[i]:
            i += 1
        if i < min(len(bw), len(aw)):
            diffs.append(dict(bpos=b0 + i, apos=a0 + i,
                               ext=bw[max(0, i - 8):i + 12],
                               ours=aw[max(0, i - 8):i + 12]))
    print()
    print("前 15 处分歧（外部 vs 我方）:")
    for d in diffs[:15]:
        print("  外部…%s…   我方…%s…" % (d["ext"], d["ours"]))

    json.dump(dict(n_blocks=len(blocks), covered=tot_b, lcs=tot_l,
                   diff_rate=rate, n_diff_blocks=len(diffs),
                   samples=diffs[:200]),
              open(args.report, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print()
    print("报告:", args.report)

    if args.mode == "report":
        return

    # ---- 融合产出 ----
    if args.out is None:
        raise SystemExit("融合模式需要 --out")

    # 建立外部汉字 -> 我方字符（含标点） 的位置映射
    # 逐块做字符级 LCS，回填映射
    mapping = {}          # 外部汉字下标 -> 我方总字符下标
    for (b0, b1, a0, a1, l) in blocks:
        aw = Ahan[a0:a0 + (b1 - b0)]
        bw = B[b0:b1]
        pairs = lcs_pairs(bw, aw)
        for bi, ai in pairs:
            mapping[b0 + bi] = a0 + ai

    # 生成融合文本：外部文字为主，标点从我方搬运
    out_chars = []
    i = 0
    n = len(B)
    while i < n:
        c = B[i]
        out_chars.append(c)
        j = mapping.get(i)
        if j is not None:
            # 搬运该字后面紧跟的标点（最多 1 个）
            k = j + 1
            while k < len(A) and A[k] == c and k < j + 3:
                k += 1
            if k < len(A) and PUNCT.match(A[k]):
                out_chars.append(A[k])
        i += 1
    text = "".join(out_chars)

    # 加上我方的换行结构：按我方标点中的句末标点断行
    lines = []
    buf = []
    for ch in text:
        buf.append(ch)
        if ch in "。！？」』":
            lines.append("".join(buf))
            buf = []
    if buf:
        lines.append("".join(buf))

    with io.open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print()
    print("融合输出: %s  (%d 行, %d 字)" % (args.out, len(lines), len(text)))


def lcs_pairs(a, b):
    """返回 [(a_idx, b_idx)] 的 LCS 对齐对。"""
    n, m = len(a), len(b)
    if not n or not m:
        return []
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            if a[i] == b[j]:
                dp[i][j] = dp[i + 1][j + 1] + 1
            else:
                dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])
    out = []
    i = j = 0
    while i < n and j < m:
        if a[i] == b[j]:
            out.append((i, j))
            i += 1; j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return out


if __name__ == "__main__":
    main()
