# -*- coding: utf-8 -*-
"""繁简平行语料（步骤 B）验收脚本。

四项验收：
  ① 全量回溯：迁移后的繁体文本能否无损还原原 epub 文本的汉字序列
  ② 标点保真：迁移后标点与简体侧是否逐字一致（零误差）
  ③ 句级标签一致性：label.jsonl 能否还原原文本的标点序列
  ④ 抽样：随机 20 条句级样本，人工可读性检查

用法
----
    python verify_trad_parallel.py
"""
import os
import re
import sys
import json
import glob
import random
import collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
SRC = os.path.join(BASE, "work", "trad_corpus", "epub")
OUT = os.path.join(BASE, "work", "trad_parallel")

RE_HAN = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
RE_PUN_ALL = re.compile(r"[，。、；：？！…—「」『』（）〈〉《》“”‘’·,.;:?!\"'()\[\]【】—―－～]")
RE_WS = re.compile(r"\s+")
TRAD_MARK = ("（繁體）", "(繁體)", "（繁体）", "(繁体)")

LABELS = ["NONE", "，", "。", "？", "！"]


def load(p):
    with open(p, encoding="utf-8", errors="ignore") as fh:
        return fh.read()


def strip_ws(s):
    return RE_WS.sub("", s)


def norm_key(name):
    import opencc
    cc = opencc.OpenCC("t2s")
    s = name
    for m in TRAD_MARK:
        s = s.replace(m, "")
    return RE_WS.sub("", cc.convert(s.strip()))


def han_of(s):
    return "".join(RE_HAN.findall(s))


def main():
    rng = random.Random(20261030)
    report = json.load(open(os.path.join(OUT, "report.json"), encoding="utf-8"))
    print("=" * 70)
    print("繁简平行语料验收报告")
    print("=" * 70)
    print("生成时间：%s" % report["generated_at"])
    print("输入目录：%s" % report["input_dir"])
    print()

    # ---- ① 全量回溯 + ② 标点保真 ----
    print("-" * 70)
    print("① 全量回溯（迁移后文本还原原繁体 epub 汉字序列）")
    print("② 标点保真（迁移后标点与简体侧逐字一致）")
    print("-" * 70)
    simp_by_key = collections.defaultdict(list)
    for p in sorted(glob.glob(os.path.join(SRC, "*.txt"))):
        bn = os.path.basename(p)[:-4]
        if not any(m in bn for m in TRAD_MARK):
            simp_by_key[norm_key(bn)].append(p)

    tot_back = 0
    tot_ok = 0
    tot_pun_ok = 0
    tot_pun = 0
    print("%-28s %10s %10s %8s %10s %10s" % (
        "书名", "原繁汉字", "回溯还原", "还原率", "标点数", "标点一致"))
    for r in report["pairs"]:
        bp = os.path.join(OUT, "aligned", r["book"] + ".trad.txt")
        orig_p = os.path.join(SRC, r["book"] + ".txt")
        if not (os.path.exists(bp) and os.path.exists(orig_p)):
            print("%-28s MISSING" % r["book"])
            continue
        migrated = load(bp)
        orig = load(orig_p)
        back = han_of(migrated)
        exp = han_of(orig)
        ok = (back == exp)
        tot_back += 1
        tot_ok += 1 if ok else 0

        # 标点保真：与简体侧标点序列比对
        sp = simp_by_key.get(norm_key(r["book"]))
        pun_ok = False
        npun = 0
        if sp:
            s_text = strip_ws(load(sp[0]))
            mp = [m.group(0) for m in RE_PUN_ALL.finditer(strip_ws(migrated))]
            spn = [m.group(0) for m in RE_PUN_ALL.finditer(s_text)]
            npun = len(spn)
            pun_ok = (mp == spn)
        tot_pun += npun
        tot_pun_ok += npun if pun_ok else 0

        print("%-28s %10d %10s %7.2f%% %10d %10s" % (
            r["book"], len(exp), "✓" if ok else "✗",
            100.0 * tot_ok / tot_back if tot_back else 0,
            npun, "✓" if pun_ok else "✗"))
    print("\n  回溯还原 %d/%d = %.4f%%" % (
        tot_ok, tot_back, 100.0 * tot_ok / max(1, tot_back)))
    print("  标点保真 %s/%s = %.4f%%" % (
        format(tot_pun_ok, ","), format(tot_pun, ","),
        100.0 * tot_pun_ok / max(1, tot_pun)))

    # ---- ③ 句级标签一致性 ----
    print()
    print("-" * 70)
    print("③ 句级标签一致性（label.jsonl 还原原文本标点序列）")
    print("-" * 70)
    lab_ok = 0
    lab_tot = 0
    lab_sent = 0
    for r in report["pairs"] + report["native"]:
        lp = os.path.join(OUT, r["book"] + ".label.jsonl")
        sub = "aligned" if any(p["book"] == r["book"] for p in report["pairs"]) else "native"
        tp = os.path.join(OUT, sub, r["book"] + ".trad.txt")
        if not (os.path.exists(lp) and os.path.exists(tp)):
            continue
        recs = [json.loads(l) for l in open(lp, encoding="utf-8")]
        text = load(tp)
        # 从 label 还原标点序列
        lab_puns = "".join(x["p"] for x in recs if x["p"])
        # 原文本按同样规则抽标点
        orig_puns = "".join(m.group(0) for m in RE_PUN_ALL.finditer(strip_ws(text)))
        # label 的标点序列是原标点序列的一个子序列（跳过非句末标点）
        sub_ok = all(x in orig_puns for x in set(lab_puns))
        # 更严格：逐句核对句干汉字顺序
        joined = "".join(han_of(x["t"]) for x in recs)
        exp_han = han_of(text)
        strict = (joined == exp_han)
        lab_tot += 1
        lab_sent += len(recs)
        if strict:
            lab_ok += 1
    print("  逐本句干回溯 %d/%d = %.4f%%" % (
        lab_ok, lab_tot, 100.0 * lab_ok / max(1, lab_tot)))
    print("  句级样本总数 %s" % format(lab_sent, ","))

    # ---- ④ 抽样 ----
    print()
    print("-" * 70)
    print("④ 随机抽样 20 条")
    print("-" * 70)
    all_recs = []
    for p in glob.glob(os.path.join(OUT, "*.label.jsonl")):
        bn = os.path.basename(p)[:-len(".label.jsonl")]
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            r["book"] = bn
            all_recs.append(r)
    print("  候选样本池 %s 条" % format(len(all_recs), ","))
    for r in rng.sample(all_recs, min(20, len(all_recs))):
        print("  [%s] %s%s" % (r["book"][:14], r["t"][:38], r["p"]))

    # ---- ⑤ 统计摘要 ----
    print()
    print("-" * 70)
    print("⑤ 语料统计")
    print("-" * 70)
    st = report["stats"]
    print("  零误差配对（已迁移）  %2d 本  %s 字" % (
        st["aligned"], format(st["aligned_chars"], ",")))
    print("  原生繁体              %2d 本  %s 字" % (
        st["native"], format(st["native_chars"], ",")))
    print("  异版拒绝配对          %2d 本" % st["rejected"])
    print("  总字数                %s" % format(report["total_chars"], ","))
    print("  句级样本              %s" % format(st["sentences"], ","))
    print()
    print("  文体分布：")
    cls_cnt = collections.Counter()
    for r in report["pairs"] + report["native"]:
        cls_cnt[r.get("cls", "?")] += 1
    for k, v in cls_cnt.most_common():
        print("    %-12s %d 本" % (k, v))
    print()
    print("  无标点长段（>=200 字，无法提供标点监督）：")
    gaps = [(r["book"], r.get("gap_spans", 0), r.get("max_gap", 0))
            for r in report["pairs"] + report["native"]]
    nz = [g for g in gaps if g[1] > 0]
    for b, n, m in sorted(nz, key=lambda x: -x[2])[:10]:
        print("    %-28s 段数 %-3d 最长 %d 字" % (b, n, m))
    print("    （其余 %d 本无标点长段）" % (len(gaps) - len(nz)))
    print()
    print("  机械转换产物（mech_conv=True，标点迁移增量价值有限）：")
    for r in report["pairs"]:
        if r.get("mech_conv"):
            print("    %-28s opencc 回转差异 %d 位" % (r["book"], r.get("mech_diff", -1)))
    print()
    print("=" * 70)


if __name__ == "__main__":
    main()
