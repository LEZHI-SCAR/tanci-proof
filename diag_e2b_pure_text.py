# -*- coding: utf-8 -*-
"""诊断 E-2b：纯文本条件下，候选生成器的真实召回（无标注作弊）。

⚠️ **为什么重做**
   diag_e2_marker_aware.py 的 S2/S2' 报 100% 召回，但算法里有
   「位置对不上就把该 verse 末字直接塞进候选」的兜底 ⇒ **用真值作弊**。
   这违反铁律「产物内部自洽 ≠ 产物正确」。

本脚本严格约束：
   * 候选生成器**只能看**：行内纯汉字序列 + 套语词典
   * **不能看**：verse 标注、联标注、任何真值边界
   真值仅用于最后算召回。

三条候选策略：
   S1 strict        固定相位 mod-7 网格
   S2 strip-marker  先剥离套语格，再在剩余序列上取 mod-7 网格
   S3 dual-grid     S1 ∪ S2（并集，看密度代价）

先测「剥离套语后 mod-7 网格」的成立度 —— 这是 S2 的核心假设。
"""
import os
import re
import sys
import json
from collections import Counter, defaultdict

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

import lhm_grid_cands as GC

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
PUN = re.compile(r"[，。？！；：、…—,\.;:!?\"'“”‘’()（）《》\-—_ 　\t]+")


def strip_punct(s):
    return PUN.sub("", s)


def find_markers(chars, mtab, max_len=5):
    """在 chars 上找套语格（最长匹配优先）。返回 set(起始下标)。

    ⚠️ 只用词典 + 文本，不用任何标注。
    """
    marks = set()
    n = len(chars)
    i = 0
    while i < n:
        hit = None
        for L in range(min(max_len, n - i), 1, -1):
            t = "".join(chars[i:i + L])
            if t in mtab:
                hit = L
                break
        if hit:
            marks.add(i)
            i += hit
        else:
            i += 1
    return marks


def grid_after_strip(chars, marks, phase=0, step=7):
    """剥离套语格后，在剩余序列上取 mod-step 网格的**格末字**原下标。"""
    eff = [i for i in range(len(chars)) if i not in marks]
    cands = []
    # 格 k 的最后一个有效字 = eff[k*step - 1]
    for k in range(1, len(eff) // step + 1):
        j = k * step - 1
        if j < len(eff):
            cands.append(eff[j])
    return cands


def grid_strict(chars, phase=0, step=7):
    """固定相位网格：位置 ≡ phase-1 (mod step) 的下标。"""
    r = (phase - 1) % step
    return [i for i in range(r, len(chars), step)]


def eval_book(name, lines_truth, mtab):
    """lines_truth = [(chars, truth_set), ...]"""
    print("\n【%s】" % name)
    res = {}
    for tag, fn in (
        ("S1 strict       ", lambda ch, mk: grid_strict(ch, 0)),
        ("S2 strip-marker ", lambda ch, mk: grid_after_strip(ch, mk)),
        ("S3 dual-grid    ",
         lambda ch, mk: sorted(set(grid_strict(ch, 0))
                                | set(grid_after_strip(ch, mk)))),
    ):
        n_truth = n_hit = n_cand = 0
        for ch, truth in lines_truth:
            if not truth:
                continue
            cands = set(fn(ch, find_markers(ch, mtab)))
            n_truth += len(truth)
            n_cand += len(cands)
            n_hit += len(truth & cands)
        print("  %s 召回 %6.2f%%   密度 %.3f" %
              (tag, 100.0 * n_hit / max(1, n_truth), n_cand / max(1, n_truth)))
        res[tag] = (n_hit / max(1, n_truth), n_cand / max(1, n_truth))
    return res


# ------------------------------------------------------------------
def load_bsh():
    """笔生花：从源文取行（物理行号），真值末字来自步骤 D 标注集。"""
    src = os.path.join(BASE, "work", "docx", "笔生花_精校本_第七回.txt")
    raw = open(src, encoding="utf-8").read().split("\n")
    d = os.path.join(BASE, "work", "bsh_gold")
    vers = [json.loads(l) for l in open(os.path.join(d, "verses.jsonl"),
                                        encoding="utf-8") if l.strip()]
    mk = [json.loads(l) for l in open(os.path.join(d, "markers.jsonl"),
                                      encoding="utf-8") if l.strip()]
    pr = [json.loads(l) for l in open(os.path.join(d, "prose.jsonl"),
                                      encoding="utf-8") if l.strip()]

    # 行号基准：构建器用 enumerate(lines,1) 物理行号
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

    out = []
    for ln in sorted(byline):
        if ln - 1 >= len(raw):
            continue
        chars = list(strip_punct(raw[ln - 1]))
        items = sorted(byline[ln], key=lambda x: x[2])
        # 真值末字：按 ord 累加 offset
        truth = set()
        off = 0
        for kind, n, _o in items:
            if kind == "verse":
                truth.add(off + n - 1)
            off += n
        if truth:
            out.append((chars, truth))
    return out


def load_jj():
    """晋江版：从源文取行，真值末字来自步骤 A 标注集。"""
    import build_lhm_jj_verses as B
    d = os.path.join(BASE, "work", "lhm_jj_verses")
    vers = [json.loads(l) for l in open(os.path.join(d, "verses.jsonl"),
                                        encoding="utf-8") if l.strip()]
    mk = [json.loads(l) for l in open(os.path.join(d, "markers.jsonl"),
                                      encoding="utf-8") if l.strip()]
    byline = defaultdict(list)
    for r in vers:
        byline[(r["file"], r["line"])].append(
            ("verse", r.get("nchar", len(r["text"])), r.get("ord_in_line", 0)))
    for r in mk:
        byline[(r["file"], r["line"])].append(
            ("marker", r.get("nchar", len(r["text"])), r.get("ord_in_line", 0)))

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
            if not truth:
                continue
            s = raw[ln - 1].strip().lstrip("\ufeff")
            chars = list(strip_punct(s))
            if len(chars) < off:
                continue
            out.append((chars, truth))
    return out


def main():
    jj_tab = Counter()
    for l in open(os.path.join(BASE, "work", "lhm_jj_verses", "markers.jsonl"),
                  encoding="utf-8"):
        if l.strip():
            jj_tab[json.loads(l)["text"]] += 1
    bsh_tab = Counter()
    for l in open(os.path.join(BASE, "work", "bsh_gold", "markers.jsonl"),
                  encoding="utf-8"):
        if l.strip():
            bsh_tab[json.loads(l)["text"]] += 1

    print("套语表：晋江版 %d 种 / 笔生花 %d 种 / 交集 %d 种"
          % (len(jj_tab), len(bsh_tab), len(set(jj_tab) & set(bsh_tab))))

    jj = load_jj()
    bsh = load_bsh()
    print("行数：晋江版 %d / 笔生花 %d" % (len(jj), len(bsh)))

    eval_book("《榴花梦》晋江版（套语表=本书）", jj, jj_tab)
    eval_book("《笔生花》（套语表=本书·上界）", bsh, bsh_tab)
    eval_book("《笔生花》（套语表=晋江版·迁移）", bsh, jj_tab)
    eval_book("《笔生花》（无套语表）", bsh, Counter())


if __name__ == "__main__":
    main()
