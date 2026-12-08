# -*- coding: utf-8 -*-
"""**《榴花梦》誊印本缺字补记**（独立校记文件，不改动已交付的 `榴花梦-校記.txt`）。

输入：`work/lhm_missing_report.tsv`（`build_lhm_missing_report.py` 产出）
输出：`D:/文稿夹/新书/榴花梦-李桂玉/榴花梦-缺字補記.txt`

★ 为什么要单独出文件：
  誊印本 OCR **丢字 22%**，全书 552,809 行里 277,063 行（50.1%）含缺字、
  缺字总字数 410,632（与已交付校记的「缺字 423,050」同量级，独立复算吻合）。
  已交付的 `榴花梦-校記.txt` 把缺字**混在各类差异里**，
  读者无法单独检索「这一行到底少了几个字、少在哪里」。

★ 分级口径（与 `build_lhm_missing_report.py` 一致）：
  **缺字位两侧各 ≥2 字在字符级对齐上「逐位精确匹配」** ⇒ 位置可信。
    A 级 —— 缺字**位置**可信 ⇒ **给具体补字**（23,876 行，8.6%）
    B 级 —— 位置不可信（OCR 常连续丢多字）⇒ **只给缺字数，不编造位置**（253,187 行，91.4%）
  A 级的缺字数直方图是 `{1: 23874, 2: 2}` ⇒ **A 级几乎全是「缺 1 字」**。

★ 字形口径：本记**一律按繁体渲染**（与主校记一致；OCR 的简体化是伪影）。
  TSV 里的「补字」字段是**简体**（比对口径），此处统一转繁体。

★ 定位：
  `V<n>` = 1998 排印本韵句的全局序号（与主校记同一套编号）。
  `册/页/行` = 誊印影印本侧的物理位置（册号、页号、页内行号）。
"""
import os
import io
import json
import sys
import collections
import argparse

BASE = os.path.dirname(os.path.abspath(__file__))
NEWBOOK = r"D:/文稿夹/新书/榴花梦-李桂玉"

DEFAULT_TSV = os.path.join(BASE, "work", "lhm_missing_report.tsv")
DEFAULT_OUT = os.path.join(NEWBOOK, "榴花梦-缺字補記.txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", default=DEFAULT_TSV)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--max-show", type=int, default=0,
                    help=">0 则每段只写前 N 条（调试用）；0 = 全量")
    ap.add_argument("--stats-only", action="store_true", help="只统计不写文件")
    args = ap.parse_args()

    import opencc
    _s2t = opencc.OpenCC("s2t")

    if not os.path.exists(args.tsv):
        print("找不到清单：%s" % args.tsv, file=sys.stderr)
        return 1

    rows = []
    with io.open(args.tsv, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        idx = {k: i for i, k in enumerate(header)}
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < len(header):
                continue
            rows.append(p)

    stat = collections.Counter()
    hist_A = collections.Counter()
    hist_B = collections.Counter()
    n_missing_A = 0
    n_missing_B = 0
    vol_stat = collections.Counter()
    vol_missing = collections.Counter()

    for p in rows:
        g = p[idx["等级"]]
        n = int(p[idx["缺字数"]])
        stat[g] += 1
        vol = int(p[idx["册"]])
        vol_stat[vol] += 1
        vol_missing[vol] += n
        if g == "A":
            hist_A[n] += 1
            n_missing_A += n
        else:
            hist_B[n] += 1
            n_missing_B += n

    n_rows = len(rows)
    print("清单 %d 行：A %d / B %d" % (n_rows, stat["A"], stat["B"]))
    print("缺字总字数：A %d + B %d = %d" % (n_missing_A, n_missing_B,
                                          n_missing_A + n_missing_B))
    print("A 级缺字数直方图：%s" % dict(sorted(hist_A.items())))
    print("B 级缺字数直方图：%s" % dict(sorted(hist_B.items())))

    if args.stats_only:
        return 0

    # ---- 写文件 ----
    with io.open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("《榴花梦》誊印本缺字补记（机器初校，独立于主校记）\n")
        f.write("底本：1998 影印排印本　参校：誊印影印本（OCR，繁体）\n")
        f.write("定位：V<n> = 1998 排印本韵句全局序号（与《榴花梦-校記.txt》同一套编号）；\n")
        f.write("　　　册/页/行 = 誊印影印本侧物理位置。\n")
        f.write("字形：本记一律按**繁体**渲染（OCR 的简体化是伪影）。\n")
        f.write("分级：缺字位两侧各 ≥2 字在字符级对齐上**逐位精确匹配** ⇒ 位置可信。\n")
        f.write("　　　A 级 ⇒ 给具体补字；B 级 ⇒ **只给缺字数，不编造位置**。\n")
        f.write("统计：%s\n"
                % json.dumps({"缺字行": n_rows,
                              "A级·可补": stat["A"], "A级·缺字数": n_missing_A,
                              "B级·仅字数": stat["B"], "B级·缺字数": n_missing_B,
                              "缺字总字数": n_missing_A + n_missing_B,
                              "A级缺字数直方图": dict(hist_A),
                              "B级缺字数直方图": dict(hist_B)},
                             ensure_ascii=False))
        f.write("\n")

        f.write("【零】体例与可信度声明\n")
        f.write("  ① 本记只记**缺字**（誊印本 OCR 漏掉的字），不记异文、"
                "不记残字、\n     不记补行 —— 那三类见《榴花梦-校記.txt》。\n")
        f.write("  ② **缺字数可信，缺字位置大多不可信**：OCR 常连续丢掉多个字\n"
                "     （一列只剩 3~4 字），位置一旦不可信，**编造补字就是造假**。\n")
        f.write("  ③ 因此 A 级只占 %d/%d = %.1f%%，且 A 级几乎全是「缺 1 字」\n"
                "     （直方图 %s）—— **能确定补字的地方，本就只有这么多**。\n"
                % (stat["A"], n_rows, 100.0 * stat["A"] / max(1, n_rows),
                   dict(sorted(hist_A.items()))))
        f.write("  ④ 本记是**机器初校**结果，不是定稿。\n")
        f.write("  ⑤ 主校记《榴花梦-校記.txt》与本记**互补**，两记都不写回正文\n"
                "     （校订本正文恒等于 1998 底本）。\n")
        f.write("\n")

        # 分段写出（按 V 号 = 书本顺序排序，便于通读）
        segA, segB = [], []
        for p in rows:
            v = int(p[idx["V号"]])
            vol = int(p[idx["册"]])
            pg = int(p[idx["页"]])
            ln = int(p[idx["行"]])
            n = int(p[idx["缺字数"]])
            g = p[idx["等级"]]
            pos = p[idx["缺字位"]]
            fill = p[idx["补字"]]
            adisp = p[idx["誊印行(繁)"]]
            bdisp = p[idx["底本句(繁)"]]
            loc = "V%-7d (册%-3d 页%-4d 行%-3d)" % (v, vol, pg, ln)
            if g == "A":
                fill_t = _s2t.convert(fill)
                segA.append((v, ln, "  %s 缺%d字 位%s 补「%s」 正「%s」／誊「%s」\n"
                             % (loc, n, pos, fill_t, bdisp, adisp)))
            else:
                segB.append((v, ln, "  %s 缺%d字 正「%s」／誊「%s」\n"
                             % (loc, n, bdisp, adisp)))
        segA.sort(key=lambda s: (s[0], s[1]))
        segB.sort(key=lambda s: (s[0], s[1]))

        f.write("【一】缺字·位置可信·可补具体字（A 级，共 %d 条）\n" % len(segA))
        f.write("  给出补字与缺字位（位序 = 底本韵句内的字位，1 起）；"
                "按 V 号（书本顺序）排列。\n")
        for _, _, s in segA:
            f.write(s)
        f.write("\n")

        f.write("【二】缺字·位置不可信·仅给缺字数（B 级，共 %d 条）\n" % len(segB))
        f.write("  **不编造位置与补字**：OCR 连续丢多字时，缺字位无从确定；"
                "此处只给出缺字数与两侧原文。\n")
        for _, _, s in segB:
            f.write(s)
        f.write("\n")

        # 册级统计
        f.write("【附】册级缺字分布（共 %d 册）\n" % len(vol_stat))
        f.write("  册号  缺字行数  缺字总字数\n")
        for vol in sorted(vol_stat):
            f.write("  %-5d %-9d %d\n"
                    % (vol, vol_stat[vol], vol_missing[vol]))
        f.write("\n")

    size = os.path.getsize(args.out)
    print("输出：%s（%.1f MB）" % (args.out, size / 1048576.0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
