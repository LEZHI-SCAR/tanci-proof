# -*- coding: utf-8 -*-
"""E-87：新书成品质检（《子虛記》《金魚緣》）。

检查项（按《榴花梦》/《天雨花》的质检口径，阈值取同口径基准）：
  1) 回目/页标记数与源产物的页数一致；
  2) 汉字数与源产物一致（**不得因标点生产而丢字**）——最重要的一条；
  3) 标点密度（基准：1998 榴花梦排印本真值 12.22%）；
  4) 分域碎句率（韵文行 7≤len≤35 且 7 的倍数；散文行其余）；
  5) 长句（>40 字）占比；
  6) 段长中位（韵文域应 ≈7）。

用法：
  python qc_ms_product.py --spec zixuji_ms
"""
import config_paths as _cfg
import argparse
import json
import os
import re
import sys
from collections import Counter

BASE = _cfg.BASE
sys.path.insert(0, BASE)
from build_ms_product2 import SPECS, load_units  # noqa: E402

HAN = re.compile(r"[\u4e00-\u9fff]")
PUNCT = "，。？！；：、"
REF = {"density": 12.22, "short_seg": 0.09, "long_seg": 0.01,
       "seg_len_median": 7}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="zixuji_ms", choices=list(SPECS))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = SPECS[a.spec]
    path = a.out or cfg["out"]
    rep_path = os.path.join(BASE, "logs", "e87_%s.json" % a.spec)

    src_pages = load_units(a.spec)
    src_han = sum(len(HAN.findall(u)) for _, us in src_pages for u in us)
    src_units = sum(len(us) for _, us in src_pages)

    lines = open(path, encoding="utf-8").read().split("\n")
    # ★ **正文 = 第一个 ◇P 标记之后的内容**（卷首说明不计）
    #   （说明里也有「　　」缩进行 ⇒ 不能用缩进判定正文边界）
    i0 = next((i for i, l in enumerate(lines) if l.startswith("◇P")), len(lines))
    head_lines = lines[:i0]
    main_lines = lines[i0:]
    marks = [l for l in main_lines if l.startswith("◇P")]
    body = [l.strip() for l in main_lines if l.startswith("　　")]
    n_head_han = len(HAN.findall("".join(head_lines)))
    n_han = sum(len(HAN.findall(l)) for l in body)
    n_pun = sum(l.count(c) for l in body for c in PUNCT)

    # ★ 口径修正：**整书连续字符流**统计段长（跨行必须合并）
    #   （E-88：按行分段统计会低估中位段长——行的边界不是句的边界）
    runs, v_runs, p_runs = [], [], []
    cur = 0
    for l in body:
        for ch in l:
            if HAN.match(ch):
                cur += 1
            elif ch in PUNCT:
                runs.append(cur)
                cur = 0
    if cur:
        runs.append(cur)
    # 分域仍按行归类（韵文行 / 散文行）
    cur = 0
    for l in body:
        nh = len(HAN.findall(l))
        verse = (7 <= nh <= 35 and nh % 7 == 0)
        loc = []
        cur = 0
        for ch in l:
            if HAN.match(ch):
                cur += 1
            elif ch in PUNCT:
                loc.append(cur)
                cur = 0
        if cur:
            loc.append(cur)
        (v_runs if verse else p_runs).extend(loc)

    def pct(xs, cond):
        return 100.0 * sum(1 for x in xs if cond(x)) / max(1, len(xs))

    dens = 100.0 * n_pun / max(1, n_han + n_pun)
    short_all = pct(runs, lambda x: x < 3)
    long_all = pct(runs, lambda x: x > 40)
    med = sorted(runs)[len(runs) // 2] if runs else 0
    v_short = pct(v_runs, lambda x: x < 3)
    p_short = pct(p_runs, lambda x: x < 3)
    p_long = pct(p_runs, lambda x: x > 40)

    rep = dict(spec=a.spec, file=path,
               n_pages_out=len(marks), n_pages_src=len(src_pages),
               n_units_out=len(body), n_units_src=src_units,
               n_han_out=n_han, n_han_src=src_han,
               han_lost=n_han - src_han, n_punct=n_pun,
               head_han=n_head_han,
               density=dens, short_seg_pct=short_all, long_seg_pct=long_all,
               seg_len_median=med,
               verse_n=len(v_runs), verse_short_pct=v_short,
               prose_n=len(p_runs), prose_short_pct=p_short,
               prose_long_pct=p_long, ref=REF)

    checks = [
        ("页标记数与源一致", rep["n_pages_out"] == rep["n_pages_src"],
         "%d vs %d" % (rep["n_pages_out"], rep["n_pages_src"])),
        ("单元数与源一致", rep["n_units_out"] == rep["n_units_src"],
         "%d vs %d" % (rep["n_units_out"], rep["n_units_src"])),
        ("★ 汉字零丢失", rep["han_lost"] == 0,
         "%d（出 %d / 源 %d）" % (rep["han_lost"], n_han, src_han)),
        ("标点密度 9%~16%", 9.0 <= dens <= 16.0, "%.3f" % dens),
        ("韵文域碎句率 < 5%", v_short < 5.0, "%.3f" % v_short),
        ("长句(>40字) < 3%", long_all < 3.0, "%.3f" % long_all),
        ("段长中位 = 7", med == 7, med),
    ]
    ok = all(c[1] for c in checks)
    rep["all_pass"] = ok
    json.dump(rep, open(rep_path, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print("=== E-87 %s 质检 ===" % cfg["title"])
    for name, good, val in checks:
        print("  [%s] %-22s %s" % ("✔" if good else "✘", name, val))
    print("  密度 %.3f%%（基准 %.2f）｜段长中位 %d"
          % (dens, REF["density"], med))
    print("  韵文域 %d 段（碎句 %.3f%%）｜散文域 %d 段（碎句 %.3f%% / 长句 %.3f%%）"
          % (len(v_runs), v_short, len(p_runs), p_short, p_long))
    print("=> " + ("全部通过 ✔" if ok else "★ 有未通过项"))
    print("-> %s" % rep_path)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
