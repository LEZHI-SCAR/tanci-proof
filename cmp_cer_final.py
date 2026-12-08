# -*- coding: utf-8 -*-
"""交叉验证：成品 vs 《全文整理》的字级差异率。

《全文整理》是电子底本（简体），《機械校對版》是影印本 OCR（繁体）。
两者文字不完全同源（底本差异、OCR 错识），但**同一段落内**的
差异率可以粗略反映 OCR 字级错误率上界。

流程：
1. 两版都转简体（zhconv），只保留汉字
2. 用分块 LCS 对齐（块长 2000 字），逐块统计
3. 输出：全局差异率、按块分布、差异最多的块（供人工核验）

用法：python cmp_cer_final.py [--full PATH] [--final PATH]
"""
import os, sys, io, re, json, argparse

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from zhconv import to_simplified

HAN = re.compile(r"[㐀-䶿一-鿿]")


def load(path):
    t = io.open(path, encoding="utf-8", errors="ignore").read()
    t = to_simplified(t)
    return "".join(HAN.findall(t))


def lcs_blocks(a, b, blk=2000, step=1500):
    """在 b 上滑动块，与 a 做 LCS 对齐。返回 [(a_start, a_end, b_start, b_end, lcs)]"""
    out = []
    for s in range(0, max(1, len(a) - blk // 2), step):
        w = a[s:s + blk]
        if len(w) < 200:
            break
        # 在 b 的 [s*ratio 附近] 搜索最佳匹配位置
        lo = max(0, int(s * 0.95) - 3000)
        hi = min(len(b), int(s * 1.05) + 3000)
        best = None
        for bs in range(lo, hi, 500):
            seg = b[bs:bs + blk + 200]
            l = lcs_len(w, seg)
            if best is None or l > best[0]:
                best = (l, bs)
        l, bs = best
        out.append((s, s + len(w), bs, bs + blk, l))
    return out


def lcs_len(a, b):
    """滚动数组 LCS 长度（只保留一行）"""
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
    # 路径走 paths 层：用户已把《筆生花》目录移入「新书/繡像筆生花-邱心如/」，
    # 写死旧路径会读不到文件（旧版因此静默无输出）。
    import paths
    _full = paths.find("繡像筆生花-全文整理.txt")
    _final = paths.find("繡像筆生花-機械校對版.txt")
    ap.add_argument("--full", default=_full or r"D:\文稿夹\新书\繡像筆生花-全文整理.txt")
    ap.add_argument("--final", default=_final or r"D:\文稿夹\新书\繡像筆生花-機械校對版.txt")
    ap.add_argument("--out", default=os.path.join(BASE, "work", "cer_cross.json"))
    args = ap.parse_args()

    for p in (args.full, args.final):
        if not p or not os.path.exists(p):
            print("找不到文件: %s" % p)
            return

    print("加载中...")
    print("  全文整理   %s" % args.full)
    print("  機械校對版 %s" % args.final)
    A = load(args.full)     # 全文整理（简体底本）
    B = load(args.final)    # 機械校對版（OCR 繁体 -> 简体）
    print("  全文整理  汉字 %d" % len(A))
    print("  機械校對版 汉字 %d" % len(B))

    blocks = lcs_blocks(A, B)
    tot_a = tot_l = 0
    worst = []
    for (a0, a1, b0, b1, l) in blocks:
        la = a1 - a0
        tot_a += la; tot_l += l
        rate = 1 - l / max(1, la)
        worst.append((rate, a0, a1, b0, b1, l))
    worst.sort(reverse=True)

    print()
    print("=" * 62)
    print("分块对齐结果（块长 2000，步长 1500）")
    print("=" * 62)
    print("  块数 %d   对齐覆盖 全文整理 %d 字" % (len(blocks), tot_a))
    print("  LCS 匹配 %d 字" % tot_l)
    print("  字级差异率 %.2f%%  (含底本差异，非纯 OCR 错误)" % (100 * (1 - tot_l / max(1, tot_a))))

    print()
    print("差异最高的 10 块（供人工核验）：")
    for rate, a0, a1, b0, b1, l in worst[:10]:
        print("  全文整理[%6d:%6d]  差 %.2f%%" % (a0, a1, rate * 100))

    json.dump(dict(
        len_full=len(A), len_final=len(B),
        covered=tot_a, lcs=tot_l,
        diff_rate=1 - tot_l / max(1, tot_a),
        blocks=[dict(rate=r, a0=a0, a1=a1, b0=b0, b1=b1, lcs=l)
                for r, a0, a1, b0, b1, l in worst]
    ), open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print()
    print("报告:", args.out)


if __name__ == "__main__":
    main()
