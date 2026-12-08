# -*- coding: utf-8 -*-
"""步骤 E-2 验收（纯文本口径，生产口径）。

⚠️ 与 build_e2_grid_cands.py 的区别
-----------------------------------
  build_e2_grid_cands.py  = 带标注路径，测**上限**
  本脚本                    = 纯文本路径，测**真实可用性**
      候选生成器只看原始文本 + 格律，**不看任何标注**；
      真值仅用于最后算召回/密度。

三个被测域
----------
  D1 《榴花梦》晋江版（横排·人工精校）  —— 有真值 ⇒ 可算召回
  D2 《榴花梦》1998 排印本（横排行 OCR）—— 有真值（步骤 A 迁标）⇒ 可算召回
  D3 《榴花梦》誊印影印本（竖列 OCR）   —— 无真值 ⇒ 只报格律成立度

验收项
------
  ① 适用域判别：候选生成器「启用/跳过」的判别是否与真值韵文一致
  ② 候选召回率：真值韵句末字被候选覆盖的比例
  ③ 候选密度：候选数 / 真值边界数
  ④ 相位推断准确率
  ⑤ 逐行召回分布
"""
import os
import re
import sys
import json
import argparse
from collections import Counter, defaultdict

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

import lhm_grid_cands as GC
import lhm_grid_cands_text as GT

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


# ------------------------------------------------------------------
# D1 晋江版
# ------------------------------------------------------------------
def load_jj():
    """-> [(file, line, raw_text, truth_ends_set)]

    ⚠️ **两套下标口径，必须分清**
      · 候选生成器在**格位**上算（缺字占位符占 1 格）
      · p10 的字符流是**纯汉字**（占位符不进流）
    故真值必须在**格位空间**算：verse 段的末字格位下标
      = 段起点格位 + n_slot - 1
    （用 n_slot，不是 nchar！nchar 是汉字数，占位符不计入）
    """
    import build_lhm_jj_verses as B
    d = os.path.join(BASE, "work", "lhm_jj_verses")
    vers = [json.loads(l) for l in open(os.path.join(d, "verses.jsonl"),
                                        encoding="utf-8") if l.strip()]
    byline = defaultdict(list)
    for r in vers:
        byline[(r["file"], r["line"])].append(
            ("verse", r.get("n_slot", len(r["text"])), r.get("ord_in_line", 0)))
    mk = [json.loads(l) for l in open(os.path.join(d, "markers.jsonl"),
                                      encoding="utf-8") if l.strip()]
    for r in mk:
        byline[(r["file"], r["line"])].append(
            ("marker", r.get("n_slot", len(r["text"])), r.get("ord_in_line", 0)))

    files = sorted(f for f in os.listdir(B.SRC_DIR) if f.endswith(".txt")
                   and B.FULLTEXT_MARK not in f and f not in B.PROSE_FILES)
    out = []
    for fn in files:
        raw = open(os.path.join(B.SRC_DIR, fn), encoding="utf-8").read().split("\n")
        for ln in range(1, len(raw) + 1):
            key = (fn, ln)
            if key not in byline:
                continue
            items = sorted(byline[key], key=lambda x: x[2])
            truth = set()
            off = 0
            for kind, n, _o in items:
                if kind == "verse":
                    truth.add(off + n - 1)
                off += n
            if truth:
                out.append((fn, ln, raw[ln - 1], truth))
    return out


# ------------------------------------------------------------------
# D2 1998 排印本：用步骤 A 的真值迁标（对齐表）
# ------------------------------------------------------------------
def load_1998():
    """1998 排印本的真值来源：步骤 A 晋江版 ↔ 1998 的对齐表。

    若对齐表不可用，则本域只报格律成立度，不算召回。
    """
    p = os.path.join(BASE, "work", "lhm_v98_jj_align.json")
    if not os.path.exists(p):
        return None
    return p


# ------------------------------------------------------------------
# D3 影印竖列
# ------------------------------------------------------------------
def load_teng():
    d = json.load(open(os.path.join(BASE, "work", "lhm_teng_base2.json"),
                       encoding="utf-8"))
    out = []
    for pg in d["pages"]:
        us = pg.get("u") or []
        ks = pg.get("k") or []
        for i, t in enumerate(us):
            kind = ks[i] if i < len(ks) else "t"
            if kind == "t":
                out.append((pg.get("f", ""), pg.get("p", 0), t))
    return out


# ------------------------------------------------------------------
def eval_rows(rows, label, show=6):
    n_truth = n_hit = n_cand = 0
    n_rows = n_skipped = 0
    skipped_with_truth = 0        # ⚠️ 漏判（有真值却被跳过）⇒ 召回损失
    phase_ok = phase_tot = 0
    per_row = Counter()
    failures = []

    for f, ln, raw, truth in rows:
        n_rows += 1
        cands, info = GT.candidates_text(raw)
        if info["skipped"]:
            n_skipped += 1
            if truth:
                skipped_with_truth += len(truth)
            continue
        n_cand += len(cands)
        n_truth += len(truth)
        ts = truth if isinstance(truth, set) else set(truth)
        hit = len(set(cands) & ts)
        n_hit += hit
        per_row[round(100.0 * hit / max(1, len(ts)))] += 1
        if info["phase"] == 0:
            phase_ok += 1
        phase_tot += 1
        if hit < len(truth) and len(failures) < show:
            # ⚠️ 必须存**全量**真值/候选（截断会导致诊断时差集算错，
            #    出现「漏 0 个」却仍被列为失败行的假象）
            failures.append((f, ln, raw, truth, cands, info))

    print("\n" + "=" * 78)
    print("【%s】纯文本候选生成验收" % label)
    print("=" * 78)
    print("  行数 %d   启用候选的行 %d   跳过 %d（%.1f%%）"
          % (n_rows, n_rows - n_skipped, n_skipped,
             100.0 * n_skipped / max(1, n_rows)))
    print("  ① 适用域判别：跳过的行中含真值边界的 %d 个"
          % skipped_with_truth)
    if n_truth:
        print("  ② 候选召回率 %d / %d = %.4f%%" %
              (n_hit, n_truth, 100.0 * n_hit / n_truth))
        print("  ③ 候选密度   %.4f" % (n_cand / max(1, n_truth)))
        print("  ④ 相位=0 占比 %.2f%%" %
              (100.0 * phase_ok / max(1, phase_tot)))
        print("  ⑤ 逐行召回分布：")
        for k in sorted(per_row):
            if k >= 99 or per_row[k] >= 20:
                print("       %3d%%  %6d 行" % (k, per_row[k]))
    else:
        print("  （无真值，只报格律统计）")
    if failures:
        print("  失败行样例：")
        for f, ln, raw, truth, cands, info in failures:
            truth_set = truth if isinstance(truth, set) else set(truth)
            miss = sorted(truth_set - set(cands))
            extra = sorted(set(cands) - truth_set)
            print("     %s L%d phase=%d conf=%.2f 格数=%d 真值=%d 候选=%d"
                  % (f, ln, info["phase"], info["conf"], info["n_cells"],
                     len(truth), len(cands)))
            print("        漏 %d 个 %s ／ 多 %d 个 %s"
                  % (len(miss), miss[:8], len(extra), extra[:8]))
            print("        首 40 字: %s" % GT.strip_punct(raw)[:40])
    return {"n_rows": n_rows, "n_skipped": n_skipped,
            "n_truth": n_truth, "n_hit": n_hit,
            "recall": n_hit / max(1, n_truth),
            "density": n_cand / max(1, n_truth),
            "skipped_with_truth": skipped_with_truth}


def grid_stats(lines, label):
    """只报格律成立度（无真值域用）。"""
    mods = Counter()
    lens = Counter()
    n = 0
    for item in lines:
        f, ln, raw = item
        s = GT.strip_punct(raw)
        if not s:
            continue
        cells, n_han = GT.cells_of(s)
        n += 1
        lens[len(cells)] += 1
        mods[len(cells) % 7] += 1
    mult7 = sum(v for k, v in lens.items() if k >= 14 and k % 7 == 0)
    print("\n【%s】格律成立度" % label)
    print("   行数 %d   格数 mod7 分布 %s" %
          (n, {k: "%.1f%%" % (100.0 * v / n) for k, v in sorted(mods.items())}))
    print("   格数 ≥14 且为 7 倍数：%d (%.1f%%)  ← 候选生成器可启用比例"
          % (mult7, 100.0 * mult7 / max(1, n)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(BASE, "work", "lhm_grid_cands"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rep = {}

    jj = load_jj()
    rep["jj"] = eval_rows(jj, "D1《榴花梦》晋江版（横排·人工精校）")

    teng = load_teng()
    grid_stats(teng, "D3《榴花梦》誊印影印本（竖列 OCR）")

    # D2：1998 排印本（暂无真值迁标 ⇒ 只报格律成立度）
    d2 = r"D:\文稿夹\新书\榴花梦（1998版全十册）"
    if os.path.isdir(d2):
        rows2 = []
        for fn in sorted(os.listdir(d2)):
            if not fn.endswith(".txt"):
                continue
            with open(os.path.join(d2, fn), encoding="utf-8",
                      errors="ignore") as f:
                for i, ln in enumerate(f, 1):
                    if re.match(r"^=+\s*第", ln.strip()):
                        continue
                    if len(HAN.findall(ln)) >= 3:
                        rows2.append((fn, i, ln))
        grid_stats(rows2, "D2《榴花梦》1998 影印排印本（横排行 OCR）")

    with open(os.path.join(args.out, "report_text.json"), "w",
              encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print("\n报告已写入 %s" % os.path.join(args.out, "report_text.json"))


if __name__ == "__main__":
    main()
