# -*- coding: utf-8 -*-
"""**《天雨花》機械校對版（换源重建）成品组装器**（E-61）。

与旧版（2026-10-23 交付）的差异
------------------------------
  | 项 | 旧版 | **新版** |
  |---|---|---|
  | 文字源 | 自建 RapidOCR（漏识 18.5%、**丢夹注**） | **识典古籍 OCR（+19.4%、夹注保留）** |
  | 标点 | 模型补（RoBERTa：，63.1/。33.0/？3.8/！0.0） | **原书自带标点**（，54.1/。40.7/？4.7/！0.2） |
  | 回目结构 | 目录页版面序（60 回） | 同（60 回，回目题 57 条取自识典、3 条取自旧底稿） |
  | 刻本回填 | 无 | **双源融合**（刻本繁体/异体字形回填 + 异文入校记） |

用法（环境 A）：
  D:/Python/Python314/python.exe build_tyh_product.py \\
      --dual work/tyh_dual_byhui.txt \\
      --out "D:/Program Files/WorkBuddy/bshtmp/work/天雨花-機械校對版·換源候選.txt"
"""
import config_paths as _cfg
import argparse
import collections
import json
import os
import re
import shutil
import sys

BASE = _cfg.BASE
WORK = os.path.join(BASE, "work")
V2 = os.path.join(BASE, "books", "tianyuhua_pai", "work", "book_base.json")
V4 = os.path.join(WORK, "tyh_pai_base_v4.json")
HAN = re.compile(r"[\u4e00-\u9fff]")
PUNCT = "，。？！；：、…—「」『』《》〈〉“”‘’"

HEADER = """【機械校對版說明】
本稿以《天雨花》（1934 年標點排印本，四卷 60 回）為文字骨架，
文字由**識典古籍 OCR**（ALTO 結構化導出）逐頁識別（978 頁 / 雙頁掃描），
回目結構由卷首目次頁的版面序重建（60 回回目與對聯全數恢復）。
標點由**標點模型**生成，並按**體裁分流**加強：
　　· **韻文**（唱段，行長為 7 的倍數且不超過 35 字）—— 以**格律位**為硬約束，
　　　保住七字聯末，不切碎聯句；
　　· **散文**（道白）—— 用**自由斷句**，因散文句界不落在 7 的倍數位上；
　　兩者均施加**落點最小間距**，避免碎句。

與影印原件的差異：
　一、書名與卷次題名已單獨成行；
　二、回目及對聯以卷首目次頁為準，並與正文回目行互校；
　三、**夾注（雙行小字）已保留**，為識典源獨有；
　　（註：識典源的**正文本身無標點**，僅夾注用括號標出 ⇒ 標點仍須模型補）
　四、字形經清刻本逐字回填（繁體／異體字形取刻本，內容以排印本為準），
　　　與刻本內容不同處另立《校記》；
　　　回填僅在**對齊可靠**的區段進行（區段內最長連續不等段 ≤ 3 字），
　　　錯位區段一律保留排印本原字，故正文不引入錯字。

五、《校記》為**雙源對校異文匯總**（按回給出差異率與樣例），
　　　逐條明細另存 TSV；刻本與排印本**回次切分不同**（刻本 30 回／排印本 60 回），
　　　且民國排印本對清刻本有整理改動，故差異率約 4.7%。
仍屬機器識別，形近字與繁簡異體錯誤在所難免，引用前請核對原件。

————————————————————————
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dual", default=os.path.join(WORK, "tyh_dual_byhui_punct.txt"),
                    help="按回分段、**已加标点**的正文（@@HUI 分隔）")
    ap.add_argument("--v2", default=V2)
    ap.add_argument("--v4", default=V4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default=os.path.join(BASE, "logs", "tyh_product_report.json"))
    ap.add_argument("--yiwen", default=None,
                    help="双源异文校记（按回汇总），复制到交付目录")
    a = ap.parse_args()

    # ---- 回目骨架（联句/提要用旧底稿，回目题优先用识典）----
    v2 = json.load(open(a.v2, encoding="utf-8"))
    v2c = {c["n"]: c for c in v2["chapters"]}
    v4 = json.load(open(a.v4, encoding="utf-8"))
    v4c = {c["n"]: c for c in v4["chapters"]}

    # ---- 读按回分段 ----
    per = collections.OrderedDict()
    cur = None
    with open(a.dual, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("@@HUI"):
                m = re.match(r"@@HUI(\d+)", line)
                if not m:
                    continue
                cur = int(m.group(1))
                per[cur] = []
                continue
            if cur is not None and line.strip():
                per[cur].append(line)

    lines = [HEADER.rstrip("\n")]
    n_han = 0
    n_punct = 0
    pc = collections.Counter()
    for n in sorted(per):
        c2 = v2c.get(n, {})
        title = (v4c.get(n, {}) or {}).get("title_sd") or c2.get("title") or ""
        if not title:
            title = "第%d回" % n
        lines.append(title)
        for lian in (c2.get("lian") or []):
            lines.append("　　" + lian)
        tiyi = c2.get("tiyi")
        if tiyi:
            for t in (tiyi if isinstance(tiyi, list) else [tiyi]):
                lines.append("　　" + t)
        for seg in per[n]:
            lines.append("　　" + seg)
            for ch in seg:
                if HAN.match(ch):
                    n_han += 1
                elif ch in PUNCT:
                    n_punct += 1
                    pc[ch] += 1
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    # ---- 校记随成品一同交付 ----
    yw_out = None
    if a.yiwen and os.path.exists(a.yiwen):
        yw_out = os.path.join(os.path.dirname(os.path.abspath(a.out)),
                              "天雨花-校記（雙源對校）.txt")
        shutil.copyfile(a.yiwen, yw_out)

    old = os.path.join(_cfg.NEWBOOK, r"天雨花-機械校對版.txt")
    rep = {"out": a.out, "yiwen": yw_out, "n_lines": len(lines), "n_han": n_han, "n_punct": n_punct,
           "punct_dist": {k: "%d(%.2f%%)" % (v, 100.0 * v / max(1, n_punct))
                          for k, v in pc.most_common()},
           "n_hui": len(per)}
    if os.path.exists(old):
        t = open(old, encoding="utf-8").read()
        rep["old_lines"] = t.count("\n")
        rep["old_han"] = sum(len(HAN.findall(x)) for x in t.split("\n"))
    json.dump(rep, open(a.report, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("新成品：%d 行 / %d 字 / 标点 %d" % (len(lines), n_han, n_punct))
    print("  标点分布：%s" % rep["punct_dist"])
    if "old_lines" in rep:
        print("  旧成品：%d 行 / %d 字 ⇒ 文字 %+.1f%%" %
              (rep["old_lines"], rep["old_han"],
               100.0 * (n_han - rep["old_han"]) / max(1, rep["old_han"])))
    print("  -> %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
