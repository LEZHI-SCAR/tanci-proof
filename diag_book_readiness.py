# -*- coding: utf-8 -*-
"""**各书「可开工度体检」**（Task 5 的前置体检，不依赖对齐阶段）。

背景
----
交接提示词「下一步 5」：扩展到《天雨花》《玉钏缘》《再造天》时，
《榴花梦》的两处装帧异常（册66/67 装订错序、册77 册内倒序）是**本本特有**，
换书必须**重新做装帧体检**（`diag_lhm_volseq_all.py`），不能照搬。

★ 但 `diag_lhm_volseq_all.py` 需要**册级锚点**（依赖对齐阶段）⇒
  对尚未跑到对齐的书，它**跑不起来**。
  ⇒ 本脚本做**前置体检**：在**只读 OCR 产物**上判断「离装帧体检还差几步」。

体检项
------
  ① 规模：OCR 文件数、页数、无字页比例
  ② 版式形态：每页行（栏）数分布、每行汉字长度分布
  ③ 弹词体例自洽度：行长为 7 的倍数的行占比
     （★ 弹词刻本：每栏 ≈ 一个韵句 ⇒ 漏字表现为 7/6/5/4 字；
       榴花梦实测 7 倍数行 40.6%，可作基准）
  ④ OCR 噪声率（非汉字非空白字符占比）
  ⑤ 排印本侧：行长是否为「4~5 韵句」的长行（横排行）
  ⑥ 结论：产物处于流水线哪一阶段 + 下一步清单

用法（环境 A，纯读文件）：
  D:/Python/Python314/python.exe diag_book_readiness.py --out logs/book_readiness.json
"""
import argparse
import collections
import glob
import json
import os
import re

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
PAGE_SEP = re.compile(r"^=+\s*第\s*\d+\s*页\s*=+\s*$")

# 书 → OCR 目录（可多源）
BOOKS = {
    "榴花梦(影印本·正序)": {
        "dirs": [r"D:/文稿夹/新书/榴花梦-李桂玉/誊印全本_正序"],
        "kind": "juan",          # 按册，竖排栏
        "note": "已完成全流水线（基准书）",
    },
    "玉钏缘(刻本)": {
        "dirs": [r"D:/文稿夹/新书/玉钏缘"],
        "kind": "juan",
        "note": "按卷（上/下）分文件",
    },
    "天雨花(清刻本)": {
        "dirs": [r"D:/文稿夹/新书/天雨花-陶贞怀/清同治六年(1867)纬文堂刻本"],
        "kind": "hui",
        "note": "按回分文件；工具链文档：刻本 OCR 尚未全量",
    },
    "天雨花(民国排印本)": {
        "dirs": [r"D:/文稿夹/新书/天雨花-陶贞怀/民国二十三年(1934)标点排印本"],
        "kind": "juan",
        "note": "横排、已标点 ⇒ 可作底本侧",
    },
    "再造天(道光本)": {
        "dirs": [r"D:/文稿夹/新书/再造天-侯芝/CADAL香叶阁刊本（道光本）"],
        "kind": "hui",
        "note": "按回区间分文件",
    },
    "再造天(绘图本)": {
        "dirs": [r"D:/文稿夹/新书/再造天-侯芝/NLC锦章书局石印本（绘图本）"],
        "kind": "juan",
        "note": "石印本、有绘图",
    },
}


def scan_dir(d):
    files = sorted(glob.glob(os.path.join(d, "*RapidOCRver*.txt")))
    lens = collections.Counter()
    pagecols = collections.Counter()
    n_page = n_empty = n_han = n_noise = n_line = 0
    file_pages = []
    for p in files:
        txt = open(p, encoding="utf-8", errors="replace").read()
        # 以「========== 第 N 页 ==========」切页
        chunks = re.split(r"=+\s*第\s*\d+\s*页\s*=+\s*", txt)
        chunks = [c for c in chunks if c.strip()]
        fp = 0
        for pg in chunks:
            n_page += 1
            fp += 1
            lines = [l.rstrip() for l in pg.split("\n") if l.strip()]
            if len(lines) == 1 and lines[0].startswith("无识别文字"):
                n_empty += 1
                continue
            pagecols[len(lines)] += 1
            for l in lines:
                h = HAN.findall(l)
                lens[len(h)] += 1
                n_line += 1
                n_han += len(h)
                n_noise += len(l) - len(h)
        file_pages.append((os.path.basename(p), fp))
    return dict(files=files, file_pages=file_pages, n_page=n_page, n_empty=n_empty,
                lens=lens, pagecols=pagecols, n_line=n_line, n_han=n_han, n_noise=n_noise)


def summarize(name, spec):
    files_all = []
    for d in spec["dirs"]:
        files_all += sorted(glob.glob(os.path.join(d, "*RapidOCRver*.txt")))
    if not files_all:
        return {"name": name, "status": "★ 没有 OCR 产物", "note": spec.get("note", "")}
    lens = collections.Counter()
    pagecols = collections.Counter()
    n_page = n_empty = n_han = n_noise = n_line = 0
    for p in files_all:
        txt = open(p, encoding="utf-8", errors="replace").read()
        chunks = [c for c in re.split(r"=+\s*第\s*\d+\s*页\s*=+\s*", txt) if c.strip()]
        for pg in chunks:
            n_page += 1
            lines = [l.rstrip() for l in pg.split("\n") if l.strip()]
            if len(lines) == 1 and lines[0].startswith("无识别文字"):
                n_empty += 1
                continue
            pagecols[len(lines)] += 1
            for l in lines:
                h = HAN.findall(l)
                lens[len(h)] += 1
                n_line += 1
                n_han += len(h)
                n_noise += len(l) - len(h)
    tot_lines = max(1, sum(lens.values()))
    p7 = 100.0 * sum(v for k, v in lens.items() if k and k % 7 == 0) / tot_lines
    p_long = 100.0 * sum(v for k, v in lens.items() if k >= 20) / tot_lines
    noise = 100.0 * n_noise / max(1, n_han + n_noise)
    avg_len = n_han / tot_lines
    # 判定
    if p7 >= 25 and noise < 1.0:
        stage, verdict = "制底可用（弹词刻本体例成立）", "✔ 可开工"
    elif p7 >= 25:
        stage, verdict = "制底可用但 OCR 噪声偏高", "△ 需先提质"
    elif avg_len >= 15:
        stage, verdict = "横排长行形态（排印本侧）", "✔ 可作底本侧"
    else:
        stage, verdict = "★ 栏被切碎 / 体例不成立", "✘ 需先重做 OCR 或切栏"
    return {
        "name": name,
        "dirs": spec["dirs"],
        "n_files": len(files_all),
        "n_pages": n_page,
        "n_empty_pages": n_empty,
        "empty_pct": 100.0 * n_empty / max(1, n_page),
        "n_lines": n_line,
        "n_han": n_han,
        "avg_line_len": avg_len,
        "p7_pct": p7,
        "long_line_pct": p_long,
        "noise_pct": noise,
        "line_len_top": [[k, v] for k, v in lens.most_common(8)],
        "page_cols_top": [[k, v] for k, v in pagecols.most_common(5)],
        "stage": stage,
        "verdict": verdict,
        "note": spec.get("note", ""),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(BASE, "logs", "book_readiness.json"))
    a = ap.parse_args()
    res = []
    for name, spec in BOOKS.items():
        r = summarize(name, spec)
        res.append(r)
        print("【%s】%s" % (name, r.get("verdict", "?")))
        if "n_files" not in r:
            continue
        print("   文件 %d｜页 %d（无字 %.1f%%）｜行 %d｜平均行长 %.1f"
              % (r["n_files"], r["n_pages"], r["empty_pct"], r["n_lines"], r["avg_line_len"]))
        print("   7 倍数行 %.1f%%｜长行(≥20字) %.1f%%｜OCR 噪声 %.2f%%"
              % (r["p7_pct"], r["long_line_pct"], r["noise_pct"]))
        print("   行长 Top5：%s" % r["line_len_top"][:5])
        print("   每页行数 Top3：%s" % r["page_cols_top"][:3])
        print("   ⇒ %s（%s）\n" % (r["stage"], r["note"]))
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("  -> %s" % a.out)


if __name__ == "__main__":
    main()
