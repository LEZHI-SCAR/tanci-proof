# -*- coding: utf-8 -*-
"""**誊印本缺字全量清单**（补字工作线的可交付产物）。

════════════════════════════════════════════════════════════════════
产出什么
════════════════════════════════════════════════════════════════════
校记已有【三】残字（誊印**多出**的字），但**没有「少掉的字」**。
本脚本输出全书逐行的**缺字明细**：

  work/lhm_missing_report.tsv   —— 机器可读，每行一处缺字
  work/lhm_missing_report.txt   —— 人读摘要（分级统计 + 抽样）

⚠️ **不修改任何已交付文件**（校订本 / 校记 / 機械校對版一律不动）。
   要并进校记需另走一次「请示用户 → 重跑成品脚本」的流程。

════════════════════════════════════════════════════════════════════
口径（与步骤 F 成品脚本 `lhm_make_product6.py` 严格一致）
════════════════════════════════════════════════════════════════════
  * 比对基准：**简体**（誊印 OCR 多繁体 → t2s；1998 本是简体）
  * 显示：**繁体**（校记是给人读的，OCR 的简体化是伪影）
  * `align_chars` 的 `miss` = 底本韵句有、誊印行无的**格位下标**
    （已由 `probe_e8_missing.py` 用 20 例合成样本 + 源文级重建验证）
  * **可信度分级**（缺字位两侧各 ≥2 字**逐位精确匹配**，= 步骤 F 强锚定判据）：
      A 级 —— 缺字**位置**可信 ⇒ 可给具体补字
      B 级 —— 只知缺字数，**位置不可信** ⇒ 只给缺字数

⚠️ **A 级只占 9.4%**（前 12,000 行实测）⇒ B 级**不要**编造位置。

用法：
    D:/Python/Python314/python.exe build_lhm_missing_report.py [--limit 0]
"""
import os
import re
import sys
import json
import time
import argparse
import collections

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")

import numpy as np
import opencc

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
ALIGN_DIR = os.path.join(BASE, "work", "lhm_align_page")
ALIGN = os.path.join(ALIGN_DIR, "line_map12mr.npz")
SPLIT = os.path.join(ALIGN_DIR, "split_map.npz")
BASE3 = os.path.join(BASE, "work", "lhm_teng_base3.json")
OUT_TSV = os.path.join(BASE, "work", "lhm_missing_report.tsv")
OUT_TXT = os.path.join(BASE, "work", "lhm_missing_report.txt")

HAN = re.compile(r"[一-鿿]")
_t2s = opencc.OpenCC("t2s")
_s2t = opencc.OpenCC("s2t")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 行（0=全书）")
    ap.add_argument("--sample", type=int, default=60)
    a = ap.parse_args()

    t0 = time.time()
    from lhm_make_product6 import align_chars
    from lhm_align_line import load_v98_verses
    from lhm_align_dp import load_rows

    print("载入 1998 韵句 ...", flush=True)
    verses = load_v98_verses(verbose=True)
    vtexts = [v[1] for v in verses]
    n_v = len(vtexts)

    d = json.load(open(BASE3, encoding="utf-8"))
    pages = d["pages"]
    rows = load_rows(pages)
    rtexts = [r[0] for r in rows]
    print("底稿 %d 页，正文行 %d" % (len(pages), len(rows)), flush=True)

    z = np.load(ALIGN)
    row2v = z["row2v"]
    rowmeta = z["rowmeta"] if "rowmeta" in z.files else None

    # 页 → 册号（base3 的 vol 字段）
    page_vol = {}
    for pi, pg in enumerate(pages):
        page_vol[pi] = pg.get("vol", -1)

    # 行索引 → (页下标, 页内行下标)
    rowpos = [(r[1], r[2]) for r in rows]

    M = len(rows)
    N = M if not a.limit else min(a.limit, M)
    print("处理 %d 行 ..." % N, flush=True)

    # 繁体化显示文本（一次性）
    rdisp = [_s2t.convert(t) for t in rtexts]

    out = open(OUT_TSV, "w", encoding="utf-8")
    out.write("行号\t册\t页\t行\tV号\t等级\t缺字数\t缺字位\t补字\t"
              "异文数\t残字数\t誊印行(繁)\t底本句(繁)\n")

    stat = collections.Counter()
    hist = collections.Counter()
    hist_A = collections.Counter()
    samples = []
    n_missing_total = 0

    for ri in range(N):
        v = int(row2v[ri])
        if v < 0:
            stat["no_align"] += 1
            continue
        pi, li = rowpos[ri]
        a_txt = "".join(HAN.findall(_t2s.convert(rtexts[ri])))
        b_txt = vtexts[v]
        if not a_txt or not b_txt:
            continue
        pairs, miss, wrong, extra = align_chars(a_txt, b_txt)
        if not miss:
            stat["no_miss"] += 1
            continue
        stat["miss_rows"] += 1
        n_missing_total += len(miss)
        hist[len(miss)] += 1

        # 强锚定分级：缺字位两侧各 ≥2 位逐位精确匹配
        exact = set()
        for ia, ib in pairs:
            if a_txt[ia] == b_txt[ib]:
                exact.add(ib)
        grade = "A"
        for ib in miss:
            left = sum(1 for k in range(ib - 1, max(-1, ib - 3), -1) if k in exact)
            right = sum(1 for k in range(ib + 1, min(len(b_txt), ib + 3)) if k in exact)
            if left < 2 or right < 2:
                grade = "B"
                break
        stat["grade_" + grade] += 1
        if grade == "A":
            hist_A[len(miss)] += 1

        pos = ",".join(str(x + 1) for x in miss)
        fill = "".join(b_txt[x] for x in miss)
        vol = page_vol.get(pi, -1)
        adisp = rdisp[ri]
        bdisp = _s2t.convert(b_txt)
        out.write("%d\t%d\t%d\t%d\t%d\t%s\t%d\t%s\t%s\t%d\t%d\t%s\t%s\n"
                  % (ri, vol, pi + 1, li + 1, v, grade, len(miss), pos, fill,
                     len(wrong), len(extra), adisp, bdisp))
        if len(samples) < a.sample * 4:
            samples.append((grade, v, adisp, bdisp, pos, fill, len(wrong),
                            len(extra)))
        if (ri + 1) % 50000 == 0:
            print("  %d 行，用时 %.0fs，缺字行 %d"
                  % (ri + 1, time.time() - t0, stat["miss_rows"]), flush=True)

    out.close()

    samples.sort(key=lambda s: (s[0] != "A", s[1]))
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write("《榴花梦》誊印影印本 缺字清单（底本 = 1998 影印排印本）\n")
        f.write("生成脚本 build_lhm_missing_report.py；处理行数 %d\n\n" % N)
        f.write("【分级判据】缺字位两侧各 ≥2 字在字符级对齐上**逐位精确匹配**\n")
        f.write("  A 级 = 缺字**位置**可信 ⇒ 可给出具体补字\n")
        f.write("  B 级 = 只知缺字数，**位置不可信** ⇒ 只给缺字数（OCR 常连续丢多字）\n\n")
        f.write("【总览】\n")
        f.write("  处理行 %d；对上底本 %d；含缺字的行 %d\n"
                % (N, N - stat["no_align"], stat["miss_rows"]))
        f.write("  缺字总字数 %d\n" % n_missing_total)
        f.write("  A 级 %d 行（%.1f%%）  B 级 %d 行（%.1f%%）\n\n"
                % (stat["grade_A"], 100.0 * stat["grade_A"] / max(1, stat["miss_rows"]),
                   stat["grade_B"], 100.0 * stat["grade_B"] / max(1, stat["miss_rows"])))
        f.write("【缺字数直方图（全部）】%s\n" % dict(sorted(hist.items())))
        f.write("【缺字数直方图（A 级）】%s\n\n" % dict(sorted(hist_A.items())))
        f.write("【抽样（A 级在前，前 %d 条）】\n" % a.sample)
        for g, v, ad, bd, pos, fill, nw, ne in samples[:a.sample]:
            f.write("  [%s] V%-7d 誊印「%s」底本「%s」缺第 %s 字 → 补「%s」"
                    "（异文 %d、残字 %d）\n"
                    % (g, v, ad, bd, pos, fill, nw, ne))
    print("\n-> %s" % OUT_TSV)
    print("-> %s" % OUT_TXT)
    print("处理 %d 行，含缺字 %d 行，缺字总字数 %d（A 级 %d / B 级 %d），用时 %.0fs"
          % (N, stat["miss_rows"], n_missing_total,
             stat["grade_A"], stat["grade_B"], time.time() - t0))


if __name__ == "__main__":
    main()
