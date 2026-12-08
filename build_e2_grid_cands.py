# -*- coding: utf-8 -*-
"""步骤 E-2 端到端：候选生成 + 召回验收。

输入：步骤 A（晋江版）/ 步骤 D（笔生花）的标注集
输出：work/lhm_grid_cands/ —— 候选集统计 + 验收报告

验收口径（与步骤 C/D 一致，全部**独立于被验收对象**）：
  ① 候选召回率：真值韵句末字被候选集覆盖的比例
  ② 候选密度：候选数 / 真值边界数（越接近 1 越省算力）
  ③ 相位分布
  ④ 逐行召回分布 + 失败行归因
  ⑤ 候选三分类标签分布（联上句 / 联下句 / 非边界）—— 判定头的信噪比
"""
import os
import re
import sys
import json
import glob
import argparse
from collections import Counter, defaultdict

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

import lhm_grid_cands as GC


# ------------------------------------------------------------------
# 晋江版：从源文重跑行内切分
# ------------------------------------------------------------------
def build_jj_segments():
    import build_lhm_jj_verses as B

    files = sorted(
        f for f in glob.glob(os.path.join(B.SRC_DIR, "*.txt"))
        if B.FULLTEXT_MARK not in os.path.basename(f)
    )
    rows = []
    for path in files:
        base = os.path.basename(path)
        # ⚠️ 散文文件（序/自序/目录）走的是散文分支，不是韵文行，
        #    必须排除，否则会把散文行当韵文行算相位。
        if base in B.PROSE_FILES:
            continue
        raw_lines = open(path, encoding="utf-8").read().split("\n")
        fixed = [B.normalize_punct(l) for l in raw_lines]
        for ln, line in enumerate(fixed, 1):
            s = line.strip().lstrip("\ufeff")
            if not s:
                continue
            subs = B.split_subs(B.split_sentences(s))
            if B.is_title_line(subs, s):
                continue
            segments = []
            offset = 0
            for core, tail in B.split_sentences(s):
                for kind, payload, own_tail in B.classify_segment(
                        core, tail, not segments):
                    segments.append((offset, payload["n_han"], kind))
                    offset += payload["n_han"]
            if any(k == "verse" for _o, _n, k in segments):
                rows.append((base, ln, segments))
    return rows


# ------------------------------------------------------------------
# 笔生花：从步骤 D 标注集反推段序列
# ------------------------------------------------------------------
def build_bsh_segments():
    d = os.path.join(BASE, "work", "bsh_gold")
    vers = [json.loads(l) for l in
            open(os.path.join(d, "verses.jsonl"), encoding="utf-8") if l.strip()]
    mk = [json.loads(l) for l in
          open(os.path.join(d, "markers.jsonl"), encoding="utf-8") if l.strip()]
    pr = [json.loads(l) for l in
          open(os.path.join(d, "prose.jsonl"), encoding="utf-8") if l.strip()]

    byline = defaultdict(list)
    for r in vers:
        byline[r["line"]].append(("verse", r.get("nchar", len(r["text"])),
                                  r.get("ord_in_line", 0)))
    for r in mk:
        byline[r["line"]].append(("marker", r.get("nchar", len(r["text"])),
                                  r.get("ord_in_line", 0)))
    for r in pr:
        byline[r["line"]].append(("prose", r.get("nchar", len(r["text"])),
                                  r.get("ord_in_line", 0)))

    rows = []
    for ln in sorted(byline):
        items = sorted(byline[ln], key=lambda x: x[2])
        segments = []
        offset = 0
        for kind, n, _o in items:
            segments.append((offset, n, kind))
            offset += n
        if any(k == "verse" for _o, _n, k in segments):
            rows.append(("笔生花_精校本_第七回.txt", ln, segments))
    return rows


def eval_rows(rows, label, show_fail=6):
    n_truth = 0
    n_hit = 0
    n_cand = 0
    per_row = Counter()
    failures = []
    label_dist = Counter()
    phase_hist = Counter()

    for f, ln, segments in rows:
        truth = GC.truth_ends(segments)
        if not truth:
            continue
        cands, infos = GC.candidates_for_line(segments)
        n_truth += len(truth)
        n_cand += len(cands)
        cs = set(cands)
        ts = set(truth)
        hit = len(cs & ts)
        n_hit += hit
        per_row[round(100.0 * hit / len(truth))] += 1
        for inf in infos:
            phase_hist[inf["phase"]] += 1

        # 候选三分类标签：
        #   1 = 联上句末（真值边界，且在 run 内是奇数个 verse）
        #   2 = 联下句末（真值边界，且是偶数个 verse）
        #   0 = 非边界（候选但不是真值末字）
        n_pos = 0
        for _rs, vs in GC.split_runs(segments):
            for vi, (voff, vn, _k) in enumerate(vs):
                tend = voff + vn - 1
                if tend in cs:
                    label_dist[1 if vi % 2 == 0 else 2] += 1
                    n_pos += 1
        label_dist[0] += len(cs) - n_pos

        if hit < len(truth) and len(failures) < show_fail:
            failures.append((f, ln, segments[:8], truth[:8], cands[:8], infos))

    print("\n" + "=" * 78)
    print("【%s】候选生成验收" % label)
    print("=" * 78)
    print("  行数 %d   真值末字 %d   候选数 %d" % (len(rows), n_truth, n_cand))
    print("  ① 候选召回率 %d / %d = %.4f%%" %
          (n_hit, n_truth, 100.0 * n_hit / max(1, n_truth)))
    print("  ② 候选密度   %.4f" % (n_cand / max(1, n_truth)))
    print("  ③ 相位分布（按 run 计） %s" % dict(sorted(phase_hist.items())))
    tot = sum(label_dist.values())
    print("  ⑤ 候选三分类标签分布（判定头信噪比）：")
    print("       非边界(0) %6d  %5.2f%%" %
          (label_dist[0], 100.0 * label_dist[0] / max(1, tot)))
    print("       联上句(1) %6d  %5.2f%%" %
          (label_dist[1], 100.0 * label_dist[1] / max(1, tot)))
    print("       联下句(2) %6d  %5.2f%%" %
          (label_dist[2], 100.0 * label_dist[2] / max(1, tot)))
    print("  ④ 逐行召回分布：")
    for k in sorted(per_row):
        if k >= 99 or per_row[k] >= 20:
            print("       %3d%%  %6d 行" % (k, per_row[k]))
    if failures:
        print("  ④ 失败行样例：")
        for f, ln, segs, truth, cands, infos in failures:
            print("       %s L%d  phase=%s" %
                  (f, ln, [i["phase"] for i in infos]))
            print("          segs=%s" % (segs[:6],))
            print("          truth=%s" % (truth[:6],))
            print("          cands=%s" % (cands[:6],))
    return {"n_truth": n_truth, "n_hit": n_hit,
            "recall": n_hit / max(1, n_truth),
            "density": n_cand / max(1, n_truth),
            "phase_hist": dict(phase_hist),
            "label_dist": dict(label_dist)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(BASE, "work", "lhm_grid_cands"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rep = {}
    rep["jj"] = eval_rows(build_jj_segments(), "《榴花梦》晋江版（步骤 A）")
    rep["bsh"] = eval_rows(build_bsh_segments(), "《笔生花》金标准（步骤 D）")

    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print("\n报告已写入 %s" % os.path.join(args.out, "report.json"))


if __name__ == "__main__":
    main()
