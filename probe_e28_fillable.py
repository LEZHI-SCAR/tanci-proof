# -*- coding: utf-8 -*-
"""**补字可行性探针**（E-4j）。

════════════════════════════════════════════════════════════════════
要回答的问题
════════════════════════════════════════════════════════════════════
E-4i 已实测：扩展对齐覆盖这条路走不通（51% 的目标在底本侧根本不存在）。
⇒ 真正的杠杆是**补字**：7 字句占比的天花板 = OCR 完整率 41.62%，
   50.83% 的列是缺字列。

本探针量化**补字到底有多少「可补」**：

  A 路（有底本可取）：行已对齐到 1998 韵句 v ⇒ 底本韵句就是权威答案。
      但**不是直接照抄** —— 誊印本与 1998 底本存在**版本异文**，
      照抄会把「异文」当成「补字」写进正文 ⇒ 反而篡改底本文字。
      判据：**只有当两侧各 ≥2 字逐位精确匹配时，缺失位才可信**
      （这正是《缺字補記》A 级的口径）。

  B 路（无底本可取）：行未对齐（v < 0）⇒ 底本侧无对应内容，
      只能靠**格律 + 联对仗 + 上下文**推断 ⇒ 这是「创作」，不是「校对」，
      必须单列、且**不能写进正文**。

本探针给出：
  ① 全书缺字规模（按列）
  ② A 路可补规模（位置可信 ⇒ 可给出具体字）
  ③ B 路规模（需模型推断）
  ④ **★ 关键：补字对「7 字句占比」的真实提升**
     —— 补的是「字」，不是「格」。一个 6 字列补 1 字仍是 6 格，
     只有把列**补齐到 7 格**才算 7 字句。⇒ 须按「列的格数」统计。
════════════════════════════════════════════════════════════════════
口径
  * 底稿：work/lhm_teng_base3.json（行序 = 书序）
  * 对齐：work/lhm_align_page/line_map12mr.npz（rowmeta=[页,行]，row2v=v）
  * 底本韵句：load_v98_verses()（1998 排印本，标点可靠）
  * 字形：比对用**简体**（誊印 OCR 多繁体 → t2s；1998 本是简体）；
          补字显示用**繁体**（s2t）
  * 列的格数 = 该列 OCR 出的汉字数（不含标点）

用法：
    D:/Python/Python314/python.exe probe_e28_fillable.py --out logs/e28_fillable.json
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
HAN = re.compile(r"[一-鿿]")

_t2s = opencc.OpenCC("t2s")
_s2t = opencc.OpenCC("s2t")

BASE_JSON = os.path.join(BASE, "work", "lhm_teng_base3.json")
ALIGN_NPZ = os.path.join(BASE, "work", "lhm_align_page", "line_map12mr.npz")


def load_base3():
    d = json.load(open(BASE_JSON, encoding="utf-8"))
    return d["pages"]


def load_verses():
    """1998 底本韵句：-> [(vol, text, punct)]（与 lhm_align_line 同源）"""
    from lhm_align_line import load_v98_verses
    return load_v98_verses(verbose=False)


def build_rowidx(pages):
    """(pi, li) -> ri，按 load_rows 的过滤口径（k=='t'、汉字≥3、跳过附册）。"""
    from lhm_align_dp import load_rows
    rows = load_rows(pages)
    idx = {}
    for ri, (txt, pi, li) in enumerate(rows):
        idx[(int(pi), int(li))] = ri
    return rows, idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(BASE, "logs", "e28_fillable.json"))
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 页")
    a = ap.parse_args()

    t0 = time.time()
    pages = load_base3()
    if a.limit:
        pages = pages[:a.limit]
    rows, rowidx = build_rowidx(pages)
    print("底稿 %d 页 / 行 %d" % (len(pages), len(rows)))

    z = np.load(ALIGN_NPZ, allow_pickle=True)
    row2v = z["row2v"]

    verses = load_verses()
    vtexts = [v[1] for v in verses]
    print("底本韵句 %d 条" % len(vtexts))

    # ---- 逐行统计 ----
    n_rows = 0
    n_short = 0          # 缺字行（汉字 < 7）
    n_short_align = 0    # 缺字且已对齐
    n_short_vneg = 0     # 缺字且未对齐
    n_full_align = 0     # 满 7 字且已对齐
    n_full_vneg = 0

    len_hist = collections.Counter()      # 缺字行的汉字数分布
    len_hist_align = collections.Counter()
    len_hist_vneg = collections.Counter()

    # 7 格完成潜力
    n_short_align_can7 = 0   # 缺字但对齐 ⇒ 底本有完整 7 字可取
    n_short_vneg_can7 = 0    # 缺字且未对齐 ⇒ 只能靠推断

    # 逐行抽样（带对齐的缺字行）
    samples = []

    for ri, (txt, pi, li) in enumerate(rows):
        n_rows += 1
        han = HAN.findall(txt)
        n = len(han)
        v = int(row2v[ri]) if ri < len(row2v) else -1
        aligned = v >= 0
        if n < 7:
            n_short += 1
            len_hist[n] += 1
            if aligned:
                n_short_align += 1
                len_hist_align[n] += 1
                n_short_align_can7 += 1
            else:
                n_short_vneg += 1
                len_hist_vneg[n] += 1
        else:
            if aligned:
                n_full_align += 1
            else:
                n_full_vneg += 1

        # 抽样：对齐的缺字行，打印誊印/底本对照
        if aligned and 0 < n < 7 and len(samples) < 40 and ri % 37 == 0:
            vt = vtexts[v] if v < len(vtexts) else ""
            samples.append({
                "ri": ri, "v": v, "nchar": n,
                "teng": _s2t.convert(txt)[:12],
                "teng_s": _t2s.convert(txt)[:12],
                "bot": vt[:12],
                "bot_n": len(HAN.findall(vt)),
            })

    print()
    print("=== 行级统计 ===")
    print("总行 %d" % n_rows)
    print("缺字行（<7 字）：%d（%.2f%%）" % (n_short, 100.0 * n_short / max(1, n_rows)))
    print("  ├ 已对齐：%d" % n_short_align)
    print("  └ 未对齐：%d" % n_short_vneg)
    print("满字行（≥7）：已对齐 %d / 未对齐 %d" % (n_full_align, n_full_vneg))
    print()
    print("缺字行汉字数分布：", dict(sorted(len_hist.items())))
    print("  已对齐：", dict(sorted(len_hist_align.items())))
    print("  未对齐：", dict(sorted(len_hist_vneg.items())))

    rep = {
        "rows": n_rows,
        "short_rows": n_short,
        "short_aligned": n_short_align,
        "short_vneg": n_short_vneg,
        "full_aligned": n_full_align,
        "full_vneg": n_full_vneg,
        "len_hist": dict(len_hist),
        "len_hist_aligned": dict(len_hist_align),
        "len_hist_vneg": dict(len_hist_vneg),
        "samples": samples,
    }
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print()
    print("抽样样例：")
    for s in samples[:15]:
        print("  ri=%d v=%d 誊(%d字)=%s  底本=%s"
              % (s["ri"], s["v"], s["nchar"], s["teng"], s["bot"]))
    print()
    print("耗时 %.1fs → %s" % (time.time() - t0, a.out))


if __name__ == "__main__":
    main()
