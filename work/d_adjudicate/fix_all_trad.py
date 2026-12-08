# -*- coding: utf-8 -*-
"""D-⑦：全线繁体化还原（正文）+ 各书校记伪异文量化。

★ 前提：只有**底本本身是繁体**的书才做 s2t 还原。
  · 底本＝繁体（刻本/石印本/1934 排印本/手寫抄本）⇒ OCR 把繁体误识成简体 ⇒ 应还原
  · 底本＝简体（誊印本，如《榴花梦》影印本）⇒ 简体是原本事实 ⇒ **不动**
  → 白名单在此显式登记，避免把简体底本误繁體化。

用法：
  python fix_all_trad.py --apply              # 执行
  python fix_all_trad.py                      # 干跑
"""
import os, re, sys, csv, shutil, argparse, collections, opencc

DELIV = r"D:\文稿夹\新书"
BAK = r"D:\Program Files\WorkBuddy\bshtmp\work\delivered_backup_20261123_d77"
HAN = re.compile(r"[\u4e00-\u9fff]")
cc = opencc.OpenCC("s2t")

# ★ 底本为繁体的正文（可做 s2t 还原）
TRAD_BODIES = [
    ("玉釧緣-機械校對版.txt", "清刻本"),
    ("再造天-機械校對版.txt", "道光刻本"),
    ("子虛記-機械校對版.txt", "石印排印本"),
    ("金魚緣-機械校對版.txt", "手寫抄本"),
    ("天雨花-機械校對版.txt", "1934 排印本"),
    ("天雨花-機械校對版·雙源.txt", "1934 排印本"),
]
# ★ 底本为简体的正文（**不做** s2t）
SIMP_BODIES = [
    ("榴花梦-機械校對版.txt", "1998 誊印本（简体，简体是原本事实）"),
    ("榴花梦-機械校對版·補字T1.txt", "1998 誊印本（简体）"),
]

# 校记（用于伪异文量化）：(文件, 条目正则, 左标签, 右标签)
KAOJI_SPECS = [
    ("玉钏缘-校記（雙源對校）.txt",
     re.compile(r"^刻第(\d+)字\u3000「(.+?)」↔整理本「(.+?)」"), "刻本", "整理本"),
    ("再造天-校記（雙源對校）.txt",
     re.compile(r"^异文：石「(.+?)」正「(.+?)」"), "石印本", "正文"),
    ("天雨花-校記（雙源對校）.txt",
     re.compile(r"^异文：刻「(.+?)」正「(.+?)」"), "刻本", "正文"),
]


def body_report(fn, base, apply_):
    p = os.path.join(DELIV, fn)
    if not os.path.exists(p):
        print("   ✗ 缺失 %s" % fn)
        return
    src = open(p, encoding="utf-8").read()
    han = "".join(HAN.findall(src))
    simp = sum(1 for c in han if cc.convert(c) != c)
    out = cc.convert(src)
    han2 = "".join(HAN.findall(out))
    simp2 = sum(1 for c in han2 if cc.convert(c) != c)
    print("   %-34s 底本=%-10s 汉字 %7d  简体 %6d → %5d (%.2f%% → %.3f%%)  长度 %d→%d"
          % (fn[:32], base, len(han), simp, simp2,
             100 * simp / max(1, len(han)), 100 * simp2 / max(1, len(han2)),
             len(src), len(out)))
    if apply_ and simp > simp2:
        os.makedirs(BAK, exist_ok=True)
        dst = os.path.join(BAK, fn)
        if not os.path.exists(dst):
            shutil.copy2(p, dst)
        tmp = p + ".tmp"
        open(tmp, "w", encoding="utf-8", newline="").write(out)
        os.replace(tmp, p)
        print("      ✔ 已备份并替换 →", p)


def kaoji_report():
    print()
    print("── 校记伪异文量化（s2t(左)==右 且 左右不同 ⇒ 纯字形差异＝伪异文）──")
    for fn, rx, lname, rname in KAOJI_SPECS:
        p = os.path.join(DELIV, fn)
        if not os.path.exists(p):
            print("   ✗ 缺失 %s" % fn)
            continue
        n = fake = osimp = osimp_and_fake = 0
        pairs = collections.Counter()
        for ln in open(p, encoding="utf-8"):
            s = ln.strip()
            m = rx.match(s)
            if not m:
                continue
            a, b = m.group(1), m.group(2)
            if len(a) != 1 or len(b) != 1:
                continue
            n += 1
            if a != b and cc.convert(a) == b:
                fake += 1
                pairs[(a, b)] += 1
            elif cc.convert(a) != a:
                osimp += 1
        print("   %-30s 异文 %6d　伪异文 %6d (%.1f%%)　左为简体 %6d (%.1f%%)"
              % (fn[:28], n, fake, 100 * fake / max(1, n),
                 osimp, 100 * osimp / max(1, n)))
        if pairs:
            print("      top 伪异文对：",
                  "、".join("%s↔%s(%d)" % (a, b, k) for (a, b), k in pairs.most_common(8)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    print("=" * 92)
    print("D-⑦ 全线繁体化还原  %s" % ("【APPLY】" if a.apply else "【DRY-RUN】"))
    print("=" * 92)
    print("\n── ① 底本为繁体的正文（做 s2t 还原）──")
    for fn, base in TRAD_BODIES:
        body_report(fn, base, a.apply)
    print("\n── ② 底本为简体的正文（**不动**）──")
    for fn, base in SIMP_BODIES:
        p = os.path.join(DELIV, fn)
        if not os.path.exists(p):
            p = os.path.join(DELIV, "榴花梦-李桂玉", fn)
        if not os.path.exists(p):
            print("   · 未找到 %s（跳过）" % fn)
            continue
        src = open(p, encoding="utf-8").read()
        han = "".join(HAN.findall(src))
        simp = sum(1 for c in han if cc.convert(c) != c)
        print("   %-34s 底本=%-28s 简体 %d (%.1f%%)  ⇒ 保留，不动"
              % (fn[:32], base, simp, 100 * simp / max(1, len(han))))
    kaoji_report()
    if not a.apply:
        print("\n（dry-run：未改动任何文件。加 --apply 执行）")
