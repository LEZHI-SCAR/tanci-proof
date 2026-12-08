# -*- coding: utf-8 -*-
"""
D-⑭：统一双源校记生成器（子虛記／天雨花·雙源／再造天共用）

**口径（对齐 D-⑤／D-⑦ 已定案）**
  * **異文只判字義，不判字形**：
      - 刻本侧记 **OCR 原字形**（含简体误识与俗体）⇒ 需标 ⚠／◇
      - 整理本侧记 **s2t 后的规范繁体**
      - **纯字形差异**（s2t(刻)==整理本 且不同）⇒ **剔除**（伪异文）
  * ⚠ = 刻本侧是**简体形态**（OCR 把繁体误识成简体，字形不可信，须看图复核）
  * ◇ = 刻本侧是**俗体／异体**（opencc 不认的字形，多为同字异形，非异文）
  * 两源皆 OCR、无权威侧者（再造天）⇒ 校记明标「异文候选」

**输入格式适配器**：
  - tyh  ：work/tyh_dual_yiwen.txt        「异文\t刻「X」正「Y」」
  - zzt  ：work/zzt_dual_yiwen_detail.tsv （TSV：分节/类型/位置/道光字/石印字/上下文）
  - zixu ：由 build_zixu_dual.py 产出的同 TSV 格式

用法：
  D:/Python/Python314/python.exe build_dual_kaoji.py --book tyh
  D:/Python/Python314/python.exe build_dual_kaoji.py --book zzt
  D:/Python/Python314/python.exe build_dual_kaoji.py --book zixu
"""
import argparse
import collections
import os
import re
import sys

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "work", "d_adjudicate"))

import opencc

cc = opencc.OpenCC("s2t")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")

WORK = os.path.join(BASE, "work")
LOGS = os.path.join(BASE, "logs")
DELIV = r"D:\文稿夹\新书"

# ── 歧义字集（复用 D-⑨ 判据：繁体形在原生繁体语料中通行 ≥2%）──
def load_ambig():
    try:
        import ambig_rule
        a, _ = ambig_rule.build_ambig()
        return set(a)
    except Exception:
        return set()


AMBIG = load_ambig()

TAG_WARN = "⚠刻本側為簡體誤識（字形待核）"
TAG_SUSHI = "◇刻本俗寫（與整理本可能同字異形，非異文）"

SPECS = {
    "tyh": {
        "title": "天雨花",
        "left": "刻本", "right": "排印本",
        "src": os.path.join(WORK, "tyh_dual_yiwen.txt"),
        "fmt": "tyh",
        "out": os.path.join(DELIV, "天雨花-校記（雙源對校）.txt"),
        "note": "正文 = 1934 排印本骨架（字形可被刻本替换为繁体/异体）；内容差异一律入校记",
        "authority": "排印本（1934）文字可靠、自带标点，作骨架；刻本提供繁体字形与异文证据",
    },
    "zzt": {
        "title": "再造天",
        "left": "道光本", "right": "石印本",
        "src": os.path.join(WORK, "zzt_dual_yiwen_detail.tsv"),
        "fmt": "tsv",
        "out": os.path.join(DELIV, "再造天-校記（雙源對校）.txt"),
        "note": "两源皆 OCR、无权威侧 ⇒ 本清单为「异文候选」，不作定本依据",
        "authority": "★两源皆 OCR、无权威侧 ⇒ 异文候选，非定本依据",
    },
    "zixu": {
        "title": "子虛記",
        "left": "抄本", "right": "排印本",
        "src": os.path.join(WORK, "zixu_dual_yiwen_detail.tsv"),
        "fmt": "tsv",
        "out": os.path.join(DELIV, "子虛記-校記（雙源對校）.txt"),
        "note": "正文 = 排印本骨架；内容差异一律入校记",
        "authority": "排印本作骨架；抄本提供异文证据",
    },
}


def _conv_keep_ambig(s):
    """刻本侧上下文繁体化；歧义字保留原形（与正文 D-⑨ 口径一致）"""
    out = []
    for ch in s:
        t = cc.convert(ch)
        out.append(ch if (t == ch or ch in AMBIG) else t)
    return "".join(out)


def classify(a, b):
    """返回 (桶, 标签)"""
    if len(a) == 1 and len(b) == 1 and a != b and cc.convert(a) == b:
        return "字形差异", ""          # 伪异文 ⇒ 剔除
    if len(a) != 1 or len(b) != 1:
        return "多字", ""
    if cc.convert(a) != a:
        return "简体误识", TAG_WARN
    if a in AMBIG:
        return "俗体", TAG_SUSHI
    return "真异文", ""


def load_tyh(path):
    """「异文\t刻「X」正「Y」」→ 条目"""
    items = []
    rx = re.compile(r"^(异文|刻本缺字|刻本多字)\t刻「(.*?)」正「(.*?)」")
    for ln in open(path, encoding="utf-8"):
        m = rx.match(ln.rstrip("\n"))
        if not m:
            continue
        kind, a, b = m.group(1), m.group(2), m.group(3)
        # ★ 保留原始 kind（口径翻转在主循环里做）
        items.append((kind, a, b, ""))
    return items


def load_tsv(path):
    items = []
    with open(path, encoding="utf-8") as f:
        rd = csv_dict(f)
        for r in rd:
            sec = r.get("分节", "")
            typ = r.get("类型", "")
            pos = r.get("道光本位置", r.get("位置", ""))
            a = r.get("道光字", r.get("刻本字", ""))
            b = r.get("石印字", r.get("整理本字", ""))
            ctx = r.get("上下文(道光侧)", r.get("上下文", ""))
            items.append((typ, a, b, ctx, sec, pos))
    return items


def csv_dict(f):
    import csv as _csv
    return _csv.DictReader(f, delimiter="\t")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", required=True, choices=list(SPECS))
    a = ap.parse_args()
    sp = SPECS[a.book]
    print("════ 《%s》双源校记生成（%s ←→ %s）════" % (sp["title"], sp["left"], sp["right"]))
    if not os.path.exists(sp["src"]):
        print("  ★ 缺输入：%s" % sp["src"])
        return

    if sp["fmt"] == "tyh":
        raw = load_tyh(sp["src"])
        items = [(t, x, y, c) for (t, x, y, c) in raw]
    else:
        items = load_tsv(sp["src"])

    stat = collections.Counter()
    out_lines = []
    for it in items:
        if len(it) == 4:
            typ, x, y, ctx = it
            sec = ""
            pos = ""
        else:
            typ, x, y, ctx, sec, pos = it
        # ★ 天雨花口径：源文件以「刻本」为基准命名 ⇒ 需翻转
        #   「刻本缺字」＝刻本空、整理本有 ⇒ 整理本**多**（字取整理本侧 y）
        #   「刻本多字」＝刻本有、整理本空 ⇒ 整理本**缺**（字取刻本侧 x）
        if typ in ("刻本缺字", "jieque"):
            stat["整理本多"] += 1
            out_lines.append("整理本多「%s」" % _conv_keep_ambig(y))
            continue
        if typ in ("刻本多字", "jieduo"):
            stat["整理本缺"] += 1
            out_lines.append("整理本缺「%s」" % _conv_keep_ambig(x))
            continue
        if typ in ("sub", "異文", "异文"):
            y = _conv_keep_ambig(y)      # 整理本侧也规范化（歧义字保留）
            bk, tag = classify(x, y)
            stat[bk] += 1
            if bk == "字形差异":
                continue                       # 剔除伪异文
            loc = ("%s　" % sec) if sec else ""
            out_lines.append("%s%s%s「%s」↔整理本「%s」%s%s"
                             % (loc, ("位置 %s　" % pos) if pos else "", "", x, y,
                                ("　%s" % tag) if tag else "",
                                ("　%s" % _conv_keep_ambig(ctx)) if ctx else ""))
        elif typ in ("lack", "缺字", "缺", "sh_missing", "dg_missing"):
            # 刻本(左)有、��理本(右)无 ⇒ 记「整理本缺」，字取**刻本侧**
            stat["整理本缺"] += 1
            loc = ("%s　" % sec) if sec else ""
            out_lines.append("%s%s整理本缺「%s」%s" % (loc, ("位置 %s　" % pos) if pos else "", _conv_keep_ambig(x), _conv_keep_ambig(ctx)))
        elif typ in ("more", "多字", "多", "sh_extra", "dg_extra"):
            # 整理本(右)有、刻本(左)无 ⇒ 记「整理本多」，字取**整理本侧**
            stat["整理本多"] += 1
            loc = ("%s　" % sec) if sec else ""
            out_lines.append("%s%s整理本多「%s」%s" % (loc, ("位置 %s　" % pos) if pos else "", _conv_keep_ambig(y), _conv_keep_ambig(ctx)))
        else:
            stat["未知类型:" + str(typ)] += 1

    n_yw = stat["真异文"] + stat["简体误识"] + stat["俗体"]
    head = []
    head.append("《%s》校記（雙源對校）" % sp["title"])
    head.append("=" * 78)
    head.append("【兩個來源】")
    head.append("　· **底本（%s）**：%s" % (sp["left"], sp["note"]))
    head.append("　· **參校（%s）**" % sp["right"])
    head.append("")
    head.append("【D-⑤／D-⑦ 口徑】")
    head.append("　· **異文只判字義，不判字形**；刻本側以**掃描件實際字形**為準，")
    head.append("　　整理本僅作**字義參照**，其字形差異**不構成異文**；")
    head.append("　· **純字形差異**（刻本側字形 ↔ 整理本規範字，同一個字）已剔除 ⇒ **偽異文**；")
    head.append("　· 刻本側標 ⚠ 者：該字為 **OCR 把繁體刻字誤識成簡體**，字形不可信，須看圖複核；")
    head.append("　· 刻本側標 ◇ 者：**刻本俗寫／異體**，多為**同字異形，非異文**；")
    head.append("　· 逐書俗字表須按**各刻件自身**建（地區、年代不同則用字不同）。")
    head.append("")
    head.append("【權威性】%s" % sp["authority"])
    head.append("")
    head.append("統計：異文 %d〔⚠待核 %d／◇俗寫 %d〕／整理本缺 %d／整理本多 %d（剔除偽異文 %d）"
                % (n_yw, stat["简体误识"], stat["俗体"], stat["整理本缺"], stat["整理本多"], stat["字形差异"]))
    head.append("=" * 78)
    head.append("")

    text = "\n".join(head) + "\n" + "\n".join(out_lines) + "\n"
    outp = sp["out"]
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    # ★ 覆盖已交付件前先备份
    if os.path.exists(outp):
        import shutil
        bak_dir = os.path.join(WORK, "delivered_backup_20261207_d14")
        os.makedirs(bak_dir, exist_ok=True)
        shutil.copy2(outp, os.path.join(bak_dir, os.path.basename(outp)))
        print("  ★ 已备份原校记 → %s" % bak_dir)
    with open(outp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)

    tsv = os.path.join(WORK, "%s_kaoji_detail.tsv" % a.book)
    with open(tsv, "w", encoding="utf-8", newline="") as f:
        import csv as _csv
        w = _csv.writer(f, delimiter="\t")
        w.writerow(["类型", "刻本侧", "整理本侧", "标记", "上下文"])
        for ln in out_lines:
            w.writerow([ln])

    print("  输入条目 %d" % len(items))
    for k, v in stat.most_common():
        print("    %-14s %8d" % (k, v))
    print("  写出校记：%s（%.1f KB）" % (outp, os.path.getsize(outp) / 1024))
    print("  写出明细：%s" % tsv)


if __name__ == "__main__":
    main()
