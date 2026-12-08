# -*- coding: utf-8 -*-
"""诊断：给候选生成器加「套语感知」后，《笔生花》召回能到多少？

背景
----
《笔生花》的 verse 之间密集插入 3 字套语（间距 7 或 10），
固定 mod-7 相位网格因此失效（召回仅 30.56%）。
但套语在原书中**自带标点**（"最堪憐，焦勞終夜難成夢"），
故套语边界可由标点识别 ⇒ 可以把套语表当**版式词典**用。

本诊断检验三种候选生成策略在两书上的召回/密度：
  S1 strict    固定相位 mod-7 网格（当前实现）
  S2 marker-aware  锚点递推：末字间距 = 7 或 7+len(套语)
  S3 hybrid    S1 为主，S2 用于 S1 失效处

⚠️ 套语表的来源必须区分：
   - 从**被评测书自己的标注集**取 ⇒ 上界（乐观）
   - 从**训练书**（步骤 A 晋江版）取 ⇒ 真实可迁移
   本脚本两者都算，报告交集规模。
"""
import os
import sys
import json
from collections import Counter

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

import lhm_grid_cands as GC
from build_e2_grid_cands import build_bsh_segments, build_jj_segments


def load_marker_table(path):
    c = Counter()
    with open(path, encoding="utf-8") as f:
        for l in f:
            if not l.strip():
                continue
            d = json.loads(l)
            c[d["text"]] += 1
    return c


def marker_aware_candidates(segments, mtab, max_marker=5):
    """锚点递推：从 run 起点走，末字间距 = 7 或 7+len(套语)。

    segments = [(off, n_han, kind)]
    返回候选末字偏移集合（相对整行）。
    """
    cands = []
    for _rs, vs in GC.split_runs(segments):
        if not vs:
            continue
        # 需要行内文本才能查套语表 —— 由 caller 提供
        pass
    return cands


def candidates_with_text(segments, text_of, mtab, max_marker=5):
    """带行内文本的套语感知候选生成。

    text_of(off, n) -> 该段的文本
    """
    cands = []
    for _rs, vs in GC.split_runs(segments):
        if not vs:
            continue
        run_start = vs[0][0]
        run_end = vs[-1][0] + vs[-1][1]
        # 段文本索引
        seg_text = {}
        for off, n, kind in segments:
            seg_text[off] = text_of(off, n)
        # 逐 verse 推进：当前 verse 末字 = off+n-1
        i = 0
        while i < len(vs):
            off, n, kind = vs[i]
            end = off + n - 1
            cands.append(end)
            # 下一个 verse 的起点：正常 = end+1；若该处是套语则跳过
            nxt = end + 1
            if nxt < run_end:
                for mlen in range(2, max_marker + 1):
                    if nxt + mlen > run_end:
                        break
                    t = _slice_text(seg_text, segments, nxt, mlen)
                    if t is None:
                        break
                    if t in mtab:
                        nxt += mlen
                        break
            # 找到下一个 verse
            j = i + 1
            while j < len(vs) and vs[j][0] != nxt:
                if vs[j][0] > nxt:
                    break
                j += 1
            if j < len(vs) and vs[j][0] == nxt:
                i = j
            else:
                i += 1
                if i < len(vs):
                    # 位置对不上：把该 verse 末字直接加入候选（保召回）
                    cands.append(vs[i][0] + vs[i][1] - 1)
    return sorted(set(cands))


def _slice_text(seg_text, segments, start, length):
    """取 [start, start+length) 的文本；跨段则拼接。"""
    out = []
    pos = start
    end = start + length
    for off, n, kind in segments:
        seg_end = off + n
        if seg_end <= pos or off >= end:
            continue
        t = seg_text.get(off)
        if t is None:
            return None
        a = max(pos, off) - off
        b = min(end, seg_end) - off
        out.append(t[a:b])
        pos = seg_end
        if pos >= end:
            break
    if pos < end:
        return None
    return "".join(out)


def evaluate(rows, seg_text_fn, mtab, label):
    n_truth = n_hit = n_cand = 0
    for f, ln, segments in rows:
        truth = set(GC.truth_ends(segments))
        cands = set(candidates_with_text(segments, seg_text_fn, mtab))
        n_truth += len(truth)
        n_cand += len(cands)
        n_hit += len(truth & cands)
    print("  %-28s 召回 %6.2f%%   密度 %.3f" %
          (label, 100.0 * n_hit / max(1, n_truth), n_cand / max(1, n_truth)))
    return n_hit / max(1, n_truth), n_cand / max(1, n_truth)


def main():
    # ---- 笔生花 ----
    bsh_rows = build_bsh_segments()
    bsh_mk = [json.loads(l) for l in
              open(os.path.join(BASE, "work", "bsh_gold", "markers.jsonl"),
                   encoding="utf-8") if l.strip()]
    bsh_tab = Counter(m["text"] for m in bsh_mk)
    # 需要每段文本：从步骤 D 标注集取
    d = os.path.join(BASE, "work", "bsh_gold")
    vers = [json.loads(l) for l in open(os.path.join(d, "verses.jsonl"),
                                        encoding="utf-8") if l.strip()]
    mk = bsh_mk
    pr = [json.loads(l) for l in open(os.path.join(d, "prose.jsonl"),
                                      encoding="utf-8") if l.strip()]
    byline = {}
    for r in vers + mk + pr:
        byline.setdefault(r["line"], []).append(r)
    bsh_text = {}
    for ln, rs in byline.items():
        for r in sorted(rs, key=lambda x: x.get("ord_in_line", 0)):
            bsh_text[(ln, r.get("ord_in_line", 0))] = r["text"]

    def bsh_seg_text(ln):
        def f(off, n):
            # 找到覆盖该 offset 的段
            for r in sorted(byline[ln], key=lambda x: x.get("ord_in_line", 0)):
                pass
            return None
        return f

    # 直接按行重建「offset → text」映射
    def make_text_fn(rows_):
        out = {}
        for f, ln, segments in rows_:
            d2 = byline if ln in byline else None
            if d2 is None:
                continue
            off = 0
            for r in sorted(d2[ln], key=lambda x: x.get("ord_in_line", 0)):
                out[(ln, off)] = r["text"]
                off += r.get("nchar", len(r["text"]))
        return out

    txt = make_text_fn(bsh_rows)

    def bsh_text_of(ln, segments):
        def f(off, n):
            return txt.get((ln, off))
        return f

    # ---- 晋江版 ----
    jj_rows = build_jj_segments()
    jj_mk = [json.loads(l) for l in
             open(os.path.join(BASE, "work", "lhm_jj_verses", "markers.jsonl"),
                  encoding="utf-8") if l.strip()]
    jj_tab = Counter(m["text"] for m in jj_mk)
    # 晋江版段文本需从源文重建 —— 这里用标注集 verses 的 text
    jj_vers = [json.loads(l) for l in
               open(os.path.join(BASE, "work", "lhm_jj_verses", "verses.jsonl"),
                    encoding="utf-8") if l.strip()]
    jj_by = {}
    for r in jj_vers:
        jj_by.setdefault((r["file"], r["line"]), []).append(r)

    print("\n【套语表规模】")
    print("  晋江版 marker 文本种类 %d（总 %d）" % (len(jj_tab), sum(jj_tab.values())))
    print("  笔生花 marker 文本种类 %d（总 %d）" % (len(bsh_tab), sum(bsh_tab.values())))
    inter = set(jj_tab) & set(bsh_tab)
    print("  两书交集 %d 种：%s" % (len(inter), sorted(inter)[:20]))

    print("\n【《笔生花》】")
    # S1 strict
    n_truth = n_hit = n_cand = 0
    for f, ln, segments in bsh_rows:
        truth = set(GC.truth_ends(segments))
        cands, _ = GC.candidates_for_line(segments)
        n_truth += len(truth)
        n_cand += len(cands)
        n_hit += len(truth & set(cands))
    print("  %-28s 召回 %6.2f%%   密度 %.3f" %
          ("S1 strict（固定相位）", 100.0 * n_hit / max(1, n_truth),
           n_cand / max(1, n_truth)))

    # S2 marker-aware（本书自己的表 = 上界）
    n_truth = n_hit = n_cand = 0
    for f, ln, segments in bsh_rows:
        truth = set(GC.truth_ends(segments))
        cands = set(candidates_with_text(segments, bsh_text_of(ln, segments),
                                          bsh_tab))
        n_truth += len(truth)
        n_cand += len(cands)
        n_hit += len(truth & cands)
    print("  %-28s 召回 %6.2f%%   密度 %.3f" %
          ("S2 marker-aware（本书表·上界）", 100.0 * n_hit / max(1, n_truth),
           n_cand / max(1, n_truth)))

    # S2' marker-aware（只有晋江版表 = 可迁移）
    n_truth = n_hit = n_cand = 0
    for f, ln, segments in bsh_rows:
        truth = set(GC.truth_ends(segments))
        cands = set(candidates_with_text(segments, bsh_text_of(ln, segments),
                                          jj_tab))
        n_truth += len(truth)
        n_cand += len(cands)
        n_hit += len(truth & cands)
    print("  %-28s 召回 %6.2f%%   密度 %.3f" %
          ("S2' marker-aware（晋江版表·迁移）", 100.0 * n_hit / max(1, n_truth),
           n_cand / max(1, n_truth)))


if __name__ == "__main__":
    main()
