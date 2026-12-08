# -*- coding: utf-8 -*-
"""**四书成果总表 + 一键质检复跑**（交接用）。

一条命令复跑全部已交付成果的质检，并产出一张**状态总表**（JSON + Markdown），
供接手者核对「哪些交付了、质检结论是什么、已知局限是什么」。

用法
----
  "D:/Python/Python314/python.exe" qc_all_books.py \\
      --out-json logs/all_books_status.json \\
      --out-md   logs/all_books_status.md

各书的质检入口
--------------
  * 《榴花梦》     ``qc_lhm_product.py``      （交付目录八件，含正文恒等性）
  * 《榴花梦·補字T1》``verify_teng3_delivery.py``（十项交付质检）
  * 《天雨花》     ``qc_tyh_product.py``      （回目/书口/碎句/长句/密度/字数）
  * 《玉釧緣》《再造天》无独立质检脚本 ⇒ 本脚本**现算**密度与分段指标
"""
import argparse
import collections
import json
import os
import re
import subprocess
import sys

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
DEL = r"D:\文稿夹\新书"
HAN = re.compile(r"[\u4e00-\u9fff]")
PUNCT = "，。？！；：、"

# ---- 基准（1998 榴花梦排印本真值标点；实测）----
BASE_REF = {"density": 12.22, "short_seg": 0.09, "long_seg": 0.01,
            "note": "1998 榴花梦排印本真值标点（30 卷）"}

BOOKS = [
    {"key": "liuhuameng", "title": "榴花夢",
     "files": ["榴花梦-李桂玉/榴花梦-機械校對版.txt",
               "榴花梦-李桂玉/榴花梦-機械校對版·補字T1.txt",
               "榴花梦-李桂玉/榴花梦-校訂本.txt",
               "榴花梦-李桂玉/榴花梦-校記.txt",
               "榴花梦-李桂玉/榴花梦-全量差異表.tsv",
               "榴花梦-李桂玉/榴花梦-附冊校勘.txt",
               "榴花梦-李桂玉/榴花梦-缺字補記.txt",
               "榴花梦-李桂玉/榴花梦-補字位清單.txt"],
     "extra_dirs": ["榴花梦-李桂玉/誊印全本", "榴花梦-李桂玉/誊印全本_正序"],
     "kind": "对校本（有 1998 排印本底本）",
     "qc": ["qc_lhm_product.py", "verify_teng3_delivery.py"]},
    {"key": "tianyuhua", "title": "天雨花",
     "files": ["天雨花-機械校對版·雙源.txt", "天雨花-校記（雙源對校）.txt"],
     "kind": "双源对校（排印本骨架 + 刻本字形回填）",
     "qc": ["qc_tyh_product.py --file %DEL%/天雨花-機械校對版·雙源.txt "
            "--base work/tyh_pai_base_v4.json"]},
    {"key": "yuchuanyuan", "title": "玉釧緣",
     "files": ["玉釧緣-機械校對版.txt", "玉钏缘-校記（雙源對校）.txt"],
     "kind": "双源对校（刻本×1987整理本，E-72）",
     "qc": []},
    {"key": "zaizaotian", "title": "再造天",
     "files": ["再造天-機械校對版.txt", "再造天-校記（雙源對校）.txt"],
     "kind": "双源对校（道光本×绘图本，E-71）",
     "qc": []},
]


def text_metrics(path):
    """通用文本指标：字数/标点/密度/碎句/长句/段长中位。"""
    txt = open(path, encoding="utf-8", errors="replace").read()
    n_han = n_pun = 0
    runs = []
    cur = 0
    for ch in txt:
        if HAN.match(ch):
            n_han += 1
            cur += 1
        elif ch in PUNCT:
            n_pun += 1
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    short = sum(1 for r in runs if r < 3)
    long_ = sum(1 for r in runs if r > 40)
    return {
        "n_han": n_han, "n_punct": n_pun,
        "density": round(100.0 * n_pun / max(1, n_han + n_pun), 3),
        "n_seg": len(runs),
        "short_seg_pct": round(100.0 * short / max(1, len(runs)), 3),
        "long_seg_pct": round(100.0 * long_ / max(1, len(runs)), 3),
        "seg_len_median": sorted(runs)[len(runs) // 2] if runs else 0,
        "n_lines": txt.count("\n") + 1,
        "size": os.path.getsize(path),
    }


PY_EXE = r"D://Python//Python314//python.exe"


def run_cmd(cmd):
    """执行质检脚本。★ 必须带 python 解释器前缀（Windows shell 不认裸 .py）。"""
    if not cmd.lower().startswith("py"):
        cmd = '"%s" %s' % (PY_EXE, cmd)
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           cwd=BASE, timeout=1800)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except Exception as e:
        return -1, repr(e)


def builtin_qc(m):
    """**刻本两书的无脚本质检**（统一整书字符流口径）。

    阈值按基准（1998 真值：密度 12.22% / 碎句 0.09% / 长句 0.01%）设定，
    但**碎句**对刻本放宽到 15%：刻本含大量序、目次、牌记与口语道白，
    短句是正常文体（与「弹词体小说」的《天雨花》同因）。
    """
    checks = [
        ("标点密度 10%~16%", 10.0 <= m["density"] <= 16.0, m["density"]),
        ("长句(>40字) < 3%", m["long_seg_pct"] < 3.0, m["long_seg_pct"]),
        ("碎句(<3字) < 15%", m["short_seg_pct"] < 15.0, m["short_seg_pct"]),
        ("段长中位 = 7", m["seg_len_median"] == 7, m["seg_len_median"]),
    ]
    ok = all(c[1] for c in checks)
    lines = ["[%s] %-22s %s" % ("✔" if c[1] else "✘", c[0], c[2]) for c in checks]
    lines.append("⇒ " + ("全部通过 ✔" if ok else "★ 有未通过项"))
    return ok, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", default=os.path.join(BASE, "logs", "all_books_status.json"))
    ap.add_argument("--out-md", default=os.path.join(BASE, "logs", "all_books_status.md"))
    ap.add_argument("--no-qc", action="store_true", help="只统计不跑质检")
    a = ap.parse_args()

    result = {"base_ref": BASE_REF, "books": []}
    for b in BOOKS:
        rec = {"key": b["key"], "title": b["title"], "kind": b["kind"],
               "files": [], "qc": []}
        for rel in b["files"]:
            p = os.path.join(DEL, rel)
            if not os.path.exists(p):
                continue
            m = text_metrics(p) if p.endswith(".txt") else {
                "size": os.path.getsize(p), "n_lines": None}
            m["path"] = os.path.relpath(p, DEL)
            rec["files"].append(m)
        if not a.no_qc:
            for q in b["qc"]:
                cmd = q.replace("%DEL%", DEL.replace("\\", "/"))
                if q.startswith("verify_teng3_delivery.py"):
                    cmd = (cmd + " --file " +
                           os.path.join(DEL, "榴花梦-李桂玉",
                                        "榴花梦-機械校對版·補字T1.txt").replace("\\", "/")
                           + " --out logs/verify_allbooks.json")
                rc, out = run_cmd(cmd)
                tail = [ln.strip() for ln in out.split("\n") if ln.strip()][-3:]
                rec["qc"].append({"cmd": cmd, "exit": rc, "tail": tail})
            if not b["qc"] and rec["files"]:
                # ★ 刻本两书：**内建质检**（无独立脚本 ⇒ 交接不留缺口）
                ok, lines = builtin_qc(rec["files"][0])
                rec["qc"].append({"cmd": "（内建）builtin_qc", "exit": 0 if ok else 1,
                                  "tail": lines})
        result["books"].append(rec)

    json.dump(result, open(a.out_json, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    # ---- Markdown 总表 ----
    L = ["# 四书成果状态总表", "",
         "生成：`qc_all_books.py`（一键复跑全部质检）", "",
         "**基准**（1998 榴花梦排印本真值标点，30 卷）："
         "密度 %.2f%%｜碎句(<3字) %.2f%%｜长句(>40字) %.2f%%"
         % (BASE_REF["density"], BASE_REF["short_seg"], BASE_REF["long_seg"]), ""]
    L.append("> **指标口径**：本表「密度/碎句/长句」为**整书字符流**口径（含《说明》头与全部正文，标点分隔）；各书专属质检另有口径（《天雨花》按**韵文/散文分域**判定），二者不可直接互换。")
    L.append("")
    L.append("| 书 | 类型 | 交付文件 | 字数 | 标点 | 密度% | 碎句% | 长句% | 质检 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for b in result["books"]:
        main_f = b["files"][0] if b["files"] else {}
        qc_ok = all(q["exit"] == 0 for q in b["qc"]) if b["qc"] else None
        qc_s = ("全过" if qc_ok else ("未跑" if qc_ok is None else "★有失败"))
        L.append("| **%s** | %s | %d 件 | %s | %s | %s | %s | %s | %s |" % (
            b["title"], b["kind"], len(b["files"]),
            "{:,}".format(main_f.get("n_han", 0)) if main_f.get("n_han") else "-",
            "{:,}".format(main_f.get("n_punct", 0)) if main_f.get("n_punct") else "-",
            main_f.get("density", "-"), main_f.get("short_seg_pct", "-"),
            main_f.get("long_seg_pct", "-"), qc_s))
    L += ["", "## 交付明细", ""]
    for b in result["books"]:
        L.append("### %s（%s）" % (b["title"], b["kind"]))
        L.append("")
        for f in b["files"]:
            extra = ""
            if f.get("n_han"):
                extra = "｜%s 字｜%s 标点｜密度 %.2f%%" % (
                    "{:,}".format(f["n_han"]), "{:,}".format(f["n_punct"]), f["density"])
            L.append("- `%s`（%s B）%s" % (f["path"], "{:,}".format(f["size"]), extra))
        for q in b["qc"]:
            L.append("  - 质检 `%s` ⇒ exit=%s" % (q["cmd"].split(" ")[0], q["exit"]))
            for t in q["tail"]:
                L.append("    - %s" % t)
        for d in b.get("extra_dirs", []):
            L.append("- 📁 `%s`（素材目录，非交付件）" % d)
        L.append("")
    md = "\n".join(L)
    open(a.out_md, "w", encoding="utf-8", newline="\n").write(md)
    print(md)
    print("\n-> %s\n-> %s" % (a.out_json, a.out_md))


if __name__ == "__main__":
    main()
