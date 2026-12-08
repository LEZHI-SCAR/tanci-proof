# -*- coding: utf-8 -*-
"""繁简平行语料构建器 v2：**字符序列对齐** + 标点迁移。

为什么不用句级一一对应（v1 的教训）
----------------------------------
v1 要求两侧 epub 的汉字数完全相等，实测 19 组里只有 2 组满足。
差异普遍存在但都很小（+1 ~ +95 字），原因是**繁体 epub 多了目录页 / 题词 /
版权页**等非正文内容——不是正文有出入。

所以正确做法是：
  1. 抽取两侧的**汉字流**（去掉标点、空白、换行），只保留正文文字；
  2. 对两个汉字流做**字符级全局对齐**（Needleman-Wunsch）；
  3. 对齐后，把简体侧的标点位置映射到繁体侧；
  4. 输出「繁体正文 + 简体侧标点」的平行语料。

这样既容忍 epub 结构差异，又保持标点的零误差来源。

关键前提（已实测）
--------------------
  《水浒传》简体版 908,845 字符 = 繁体版 908,845 字符，121,354 个标点逐字符相同
  → 两个 epub 是同一份文本的两种字形，标点位置可零误差迁移。

产出
----
work/lhm_trad_parallel/
  ├── <书名>.trad.txt      繁体正文（汉字流 + 迁移来的标点）
  ├── <书名>.label.jsonl   逐句标签（句子文本 + 标点）
  └── report.json          统计报告（含对齐率、标点迁移率）
"""
import os
import re
import sys
import json
import time
import zipfile
import html
import argparse
import collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"
OUT = os.path.join(BASE, "work", "lhm_trad_parallel")

HAN = re.compile(r"[㐀-䶿一-鿿]")
PUNCT = "，。；：？！、"
PUNCT_SET = set(PUNCT)


def epub_paragraphs(path):
    """-> (段落列表, 全文)。段落之间用 '\x00' 分隔（保留结构，便于对齐）。"""
    z = zipfile.ZipFile(path)
    names = [n for n in z.namelist() if n.lower().endswith((".xhtml", ".html", ".htm"))]
    def key(n):
        base = os.path.basename(n)
        m = re.match(r"^(\d+)", base)
        return (int(m.group(1)) if m else 0, base)
    names.sort(key=key)
    parts = []
    for n in names:
        try:
            h = z.read(n).decode("utf-8", "replace")
        except Exception:
            continue
        h = re.sub(r"(?i)</(p|div|h[1-6]|li|tr|br)\s*>", "\x00", h)
        h = re.sub(r"(?i)<br\s*/?>", "\x00", h)
        h = re.sub(r"<[^>]+>", "", h)
        h = html.unescape(h)
        parts.append(h)
    return "\x00".join(parts)


def streams(text):
    """拆成 (汉字流, 标点流, 汉字在原文中的位置)。

    返回：
      hchars  汉字序列
      hpunct  与 hchars 等长的标点数组（该字后面紧跟的标点，没有则空）
    """
    hchars = []
    hpunct = []
    for ch in text:
        if HAN.match(ch):
            hchars.append(ch)
            hpunct.append("")
        elif ch in PUNCT_SET:
            # 挂到前一个汉字上（若多个连续标点，合并）
            if hpunct:
                hpunct[-1] += ch
    return hchars, hpunct


def nw_align(a, b, gap=-1.0, match=1.0, mismatch=-0.6):
    """字符级 NW（最大化）。返回 [(ia, ib)] 对齐对。

    a、b 等长时可用**对角线快路径**（更快）。
    """
    n, m = len(a), len(b)
    if n == m:
        # 等长：先试直接对角
        return [(i, i) for i in range(n)]
    F = [[-1e18] * (m + 1) for _ in range(n + 1)]
    F[0][0] = 0.0
    for i in range(1, n + 1):
        F[i][0] = i * gap
    for j in range(1, m + 1):
        F[0][j] = j * gap
    for i in range(1, n + 1):
        ai = a[i - 1]
        Fi, Fp = F[i], F[i - 1]
        for j in range(1, m + 1):
            d = Fp[j - 1] + (match if ai == b[j - 1] else mismatch)
            u = Fp[j] + gap
            l = Fi[j - 1] + gap
            Fi[j] = d if d >= u and d >= l else (u if u >= l else l)
    pairs = []
    i, j = n, m
    while i > 0 and j > 0:
        d = F[i - 1][j - 1] + (match if a[i - 1] == b[j - 1] else mismatch)
        u = F[i - 1][j] + gap
        l = F[i][j - 1] + gap
        cur = F[i][j]
        if abs(cur - d) < 1e-2:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif abs(cur - u) < 1e-2:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min-chars", type=int, default=10000)
    a = ap.parse_args()

    import opencc
    _t2s = opencc.OpenCC("t2s")

    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    epubs = sorted([f for f in os.listdir(NEWBOOK) if f.lower().endswith(".epub")])

    def base_of(fn):
        b = os.path.splitext(fn)[0]
        b = re.sub(r"[（(](繁體|繁体|繁體版|繁体版)[）)]\s*$", "", b)
        return _t2s.convert(b)

    def is_trad(fn):
        return bool(re.search(r"[（(](繁體|繁体|繁體版|繁体版)[）)]", fn))

    trad, simp = {}, {}
    for fn in epubs:
        b = base_of(fn)
        (trad if is_trad(fn) else simp).setdefault(b, []).append(os.path.join(NEWBOOK, fn))

    pairs = []
    for b, tl in sorted(trad.items()):
        cands = simp.get(b, [])
        if cands:
            pairs.append((cands[0], tl[0], b))
    print("繁体 epub %d，简体 %d，配对 %d 组" % (len(trad), len(simp), len(pairs)), flush=True)
    if a.limit:
        pairs = pairs[:a.limit]

    report = {"pairs": [], "tot_han": 0, "tot_sent": 0, "tot_punct": 0,
              "tot_punct_migrated": 0, "skipped": []}

    for sp, tp, name in pairs:
        st = epub_paragraphs(sp)
        tt = epub_paragraphs(tp)
        sc, spu = streams(st)
        tc, tpu = streams(tt)
        if len(sc) < a.min_chars:
            report["skipped"].append({"name": name, "why": "字数不足"})
            continue

        # 字符级对齐
        ap_ = nw_align(sc, tc)

        # 迁移标点：简体侧 (ia) 的标点 → 繁体侧 (ib)
        tpu2 = list(tpu)
        migrated = 0
        for ia, ib in ap_:
            if spu[ia]:
                if tpu2[ib]:
                    tpu2[ib] = spu[ia] if not tpu2[ib] else tpu2[ib]
                else:
                    tpu2[ib] = spu[ia]
                migrated += 1

        # 组句：繁体汉字流 + 迁移来的标点
        out_sents = []
        cur = []
        for i, ch in enumerate(tc):
            cur.append(ch)
            p = tpu2[i]
            if p:
                s = "".join(cur)
                if HAN.findall(s):
                    out_sents.append((s, p))
                cur = []
        if cur:
            s = "".join(cur)
            if HAN.findall(s):
                out_sents.append((s, ""))

        tf = os.path.join(a.out, name + ".trad.txt")
        lf = os.path.join(a.out, name + ".label.jsonl")
        with open(tf, "w", encoding="utf-8") as f:
            f.write("\n".join(s + p for s, p in out_sents) + "\n")
        with open(lf, "w", encoding="utf-8") as f:
            for s, p in out_sents:
                f.write(json.dumps({"t": s, "p": p, "n": len(HAN.findall(s))},
                                   ensure_ascii=False) + "\n")

        n_han = len(tc)
        n_pun = sum(len(p) for _, p in out_sents)
        report["pairs"].append({
            "name": name,
            "simp_han": len(sc), "trad_han": n_han,
            "align_pairs": len(ap_),
            "align_rate": round(len(ap_) / max(len(sc), 1), 4),
            "sent": len(out_sents), "punct": n_pun,
            "punct_migrated": migrated,
        })
        report["tot_han"] += n_han
        report["tot_sent"] += len(out_sents)
        report["tot_punct"] += n_pun
        report["tot_punct_migrated"] += migrated
        print("  %-22s 简%7d 繁%7d 对齐%6d(%5.1f%%) 句%6d 标点%6d"
              % (name[:22], len(sc), n_han, len(ap_),
                 100.0 * len(ap_) / max(len(sc), 1), len(out_sents), n_pun), flush=True)

    with open(os.path.join(a.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("\n=== 汇总 ===")
    print("  成功 %d 组，跳过 %d 组" % (len(report["pairs"]), len(report["skipped"])))
    print("  繁体汉字 %s  句子 %s  标点 %s"
          % (format(report["tot_han"], ","), format(report["tot_sent"], ","),
             format(report["tot_punct"], ",")))
    print("  输出 %s（用时 %.0fs）" % (a.out, time.time() - t0))


if __name__ == "__main__":
    main()
