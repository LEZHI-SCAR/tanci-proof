# -*- coding: utf-8 -*-
"""繁简平行语料对齐器（步骤 B）。

目标
----
产出「繁体 + 权威标点」语料：简体 epub 自带出版方标点，
把它的标点位置迁到原生繁体 epub 上，得到可训练的繁体标注语料。

为什么不用 opencc s2t
--------------------
opencc s2t 对一对多字形（裡/裏/里、发/發/髮、后/後、面/麵）按词组规则
择一，选错就是错字；而原生繁体 epub 用字是**底本事实**。
本脚本以原生繁体为准，只借简体侧的**标点位置**。

⚠️ 输入源必须用统一抽取器产物（work/trad_corpus/epub/*.txt）
-----------------------------------------------------------
早期版本直接解 epub HTML，与 extract_trad_epub.py 的抽取规则不同
（换行/实体/标签处理有别），导致同一本书两侧字数不等，
17 组配对里 15 组被**误判**为「字数不一致」而跳过。
同一套抽取器产出的文本才可比对。

实测基线（2026-10-30，work/trad_corpus/epub）
--------------------------------------------
32 本繁体 epub，按 opencc 归一后的书名配对：
  * 20 对有同名简体版
  * 其中 **14 对零误差**：字符数相同 + 标点位置相同 + 标点字符相同
  * 6 对为**异版/异排**（三俠五義、楊家將演義、歸蓮夢、
    毛宗崗批評本三國演義、水滸傳（金聖嘆批評本）、鏡花緣），
    锚点命中率 0%~31%、字符数不等 → **不可迁移**，显式拒绝
  * 12 本无简体对应 → 原生繁体，直接收录
另：7/14 零误差对的繁体侧是简体版跑 opencc 的机械转换产物
（opencc t2s 回转后与简体侧逐位 0 差异）→ 标注 mech_conv=True，
其标点迁移的**增量价值有限**，下游应降低采样权重。

输出（work/trad_parallel/）
---------------------------
    aligned/<书名>.trad.txt    迁移后的繁体文本（标点来自简体侧）
    native/<书名>.trad.txt     无简体对应 / 异版无法迁移的原生繁体
    <书名>.label.jsonl         逐句标签（繁体句干 + 标点 + 字数）
    sentences.jsonl            汇总句级样本（带来源与文体类别）
    report.json                全量统计与质检
"""
import os
import re
import sys
import json
import glob
import time
import argparse
import collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
EPUB_DIR = os.path.join(BASE, "work", "trad_corpus", "epub")
OUT_DIR = os.path.join(BASE, "work", "trad_parallel")

sys.path.insert(0, BASE)
try:
    import opencc
except ImportError:
    opencc = None

CC_T2S = opencc.OpenCC("t2s") if opencc else None

RE_HAN = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
RE_WS = re.compile(r"\s+")

# 全部标点（含引号/书名号等结构标点）
RE_PUN_ALL = re.compile(r"[，。、；：？！…—「」『』（）〈〉《》“”‘’·,.;:?!\"'()\[\]【】—―－～]")
# 句末标点：只有这四类才是训练标签（与 pdata6 的 LABELS 一致）
RE_SENT_END = re.compile(r"[，。？！]")
# 训练标签只取 4 类句末标点
PUN_LABEL = "，。？！"

TRAD_MARK = ("（繁體）", "(繁體)", "（繁体）", "(繁体)")
LABELS = ["NONE", "，", "。", "？", "！"]
L2I = {l: i for i, l in enumerate(LABELS)}

# 无标点长段阈值：超过此长度的连续汉字段视为「无标点原文块」，
# 其内部无法提供标点监督，单独统计。
MAX_GAP_SPAN = 200


# ---------------------------------------------------------------- 工具

def strip_trad_mark(name):
    for m in TRAD_MARK:
        name = name.replace(m, "")
    return name.strip()


def norm_key(name):
    """配对键：去繁体标记 → opencc 转简体 → 去空白。

    必须归一：繁体 epub 的**书名本身也是繁体**
    （`三國演義（繁體）` vs `三国演义`），否则配不上。
    """
    s = strip_trad_mark(name)
    if CC_T2S is not None:
        s = CC_T2S.convert(s)
    return RE_WS.sub("", s)


def is_trad_file(name):
    return any(m in name for m in TRAD_MARK)


def load_text(path):
    with open(path, encoding="utf-8", errors="ignore") as fh:
        return fh.read()


def strip_ws(s):
    return RE_WS.sub("", s)


# ---------------------------------------------------------------- 对齐

def align_pair(simp_text, trad_text):
    """把简体侧标点位置迁到繁体侧。

    返回 dict: ok / reason / simp_len / trad_len / pun_count /
              same_len / same_pos / same_char
    """
    cs = strip_ws(simp_text)
    ct = strip_ws(trad_text)
    ms_s = list(RE_PUN_ALL.finditer(cs))
    ms_t = list(RE_PUN_ALL.finditer(ct))
    same_len = (len(cs) == len(ct))
    same_pos = ([m.start() for m in ms_s] == [m.start() for m in ms_t])
    same_char = ([m.group(0) for m in ms_s] == [m.group(0) for m in ms_t])
    ok = same_len and same_pos and same_char
    reason = ""
    if not ok:
        if not same_len:
            reason = "字符数不等(简%d/繁%d, 差%+d)" % (
                len(cs), len(ct), len(ct) - len(cs))
        elif not same_pos:
            reason = "标点位置不等"
        else:
            reason = "标点字符不等"
    return {
        "ok": ok, "reason": reason,
        "simp_len": len(cs), "trad_len": len(ct),
        "pun_count": len(ms_s),
        "same_len": same_len, "same_pos": same_pos, "same_char": same_char,
    }


def mech_conv_check(simp_text, trad_text):
    """检测繁体侧是否为简体版跑 opencc s2t 的机械产物。

    判据：繁体侧 t2s 回转后与简体侧逐位比对，差异为 0 → 机械转换。
    返回 (是否机械转换, 差异位数量)。
    """
    if CC_T2S is None:
        return None, -1
    cs = strip_ws(simp_text)
    ct = strip_ws(trad_text)
    if len(cs) != len(ct):
        return False, -1
    conv = CC_T2S.convert(ct)
    diff = sum(1 for a, b in zip(conv, cs) if a != b)
    return (diff == 0), diff


def migrate_punct(simp_text, trad_text):
    """零误差迁移：用简体侧的标点序列覆盖繁体侧同位置的标点。

    因两侧字符数与标点位置完全相同，标点可按出现序号一一对应。
    """
    cs = strip_ws(simp_text)
    ct = strip_ws(trad_text)
    simp_puns = [m.group(0) for m in RE_PUN_ALL.finditer(cs)]
    out = []
    pi = 0
    for ch in ct:
        if RE_PUN_ALL.match(ch):
            out.append(simp_puns[pi] if pi < len(simp_puns) else ch)
            pi += 1
        else:
            out.append(ch)
    return "".join(out)


# ---------------------------------------------------------------- 抽句

def split_sentences(text):
    """切句 -> [(正文, 标点)]，标点归前句。

    ⚠️ 两个坑：
      1. 必须用 finditer 而非 re.split：split 会**丢弃分隔符**，
         导致标点全部丢失、整本被当成一个句子。
      2. 切分点只取**句末标点**（，。？！）——其余标点（、；：「」等）
         留在句内。若按全部标点切，引号会被切成独立片段，
         label.jsonl 的句干会丢字。
    单次遍历，O(n)。
    """
    out = []
    start = 0
    for m in RE_SENT_END.finditer(text):
        seg = text[start:m.start()].strip()
        if seg:
            out.append((seg, m.group(0)))
        start = m.end()
    tail = text[start:].strip()
    if tail:
        out.append((tail, ""))
    return out


def gap_spans(text):
    """找出连续无标点的长汉字段（>= MAX_GAP_SPAN）。

    语义：整段文本里**一个标点都没有**的长段落
    （多见于原书诗词/曲牌/引文），该处无法提供标点监督。
    """
    spans = []
    start = 0
    for m in RE_PUN_ALL.finditer(text):
        seg = text[start:m.start()]
        n = len(RE_HAN.findall(seg))
        if n >= MAX_GAP_SPAN:
            spans.append(seg)
        start = m.end()
    seg = text[start:]
    n = len(RE_HAN.findall(seg))
    if n >= MAX_GAP_SPAN:
        spans.append(seg)
    return spans


def encode_stream(text):
    """文本 -> (tokens, labels)。

    与 prep_punct_data6.encode 严格同构：
      * token 流只收汉字与换行，标点字本身不进输入
      * 标签挂在句末 token 上
    len(tokens) == len(labels) 恒成立。
    """
    toks, labs = [], []
    for body, mark in split_sentences(text):
        parts = body.split("\n")
        for pi, part in enumerate(parts):
            if pi > 0:
                toks.append("\n")
                labs.append(0)
            for ch in part:
                if RE_HAN.match(ch):
                    toks.append(ch)
                    labs.append(0)
        if toks and mark in L2I:
            labs[-1] = L2I[mark]
    return toks, labs


def classify_genre(toks, labs):
    """按句长分布粗判文体（与 prep_punct_data6 口径一致）。"""
    lens = []
    cur = 0
    for v in labs:
        if v > 0:
            lens.append(cur + 1)
            cur = 0
        else:
            cur += 1
    if cur:
        lens.append(cur)
    if not lens:
        return "trad"
    c = collections.Counter(lens)
    tot = sum(c.values())
    v7 = c.get(7, 0) / tot
    v8 = c.get(8, 0) / tot
    if v7 >= 0.25:
        return "trad_tanci"
    if max(v7, v8) >= 0.13:
        return "trad_xiqu"
    return "trad"


# ---------------------------------------------------------------- 主流程

def write_book(out_dir, sub, bn, text, label_recs):
    d = os.path.join(out_dir, sub)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, bn + ".trad.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)
    with open(os.path.join(out_dir, bn + ".label.jsonl"), "w", encoding="utf-8") as fh:
        for r in label_recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--min-chars", type=int, default=10000)
    args = ap.parse_args()
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)

    t0 = time.time()
    st = collections.Counter()
    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "input_dir": EPUB_DIR,
        "pairs": [], "native": [], "rejected": [],
    }

    # ---- 1. 扫描与配对 ----
    all_files = sorted(glob.glob(os.path.join(EPUB_DIR, "*.txt")))
    trad_files, simp_files = [], []
    for p in all_files:
        bn = os.path.basename(p)[:-4]
        (trad_files if is_trad_file(bn) else simp_files).append((bn, p))

    simp_by_key = collections.defaultdict(list)
    for bn, p in simp_files:
        simp_by_key[norm_key(bn)].append((bn, p))

    report["trad_total"] = len(trad_files)
    report["simp_total"] = len(simp_files)

    # ---- 2. 逐本处理 ----
    for bn, tp in trad_files:
        trad_text = load_text(tp)
        key = norm_key(bn)
        cands = simp_by_key.get(key, [])

        if not cands:
            # --- 无简体对应：原生繁体，直接收录 ---
            toks, labs = encode_stream(trad_text)
            if len(toks) < 4000:
                st["native_skipped_short"] += 1
                continue
            cls = classify_genre(toks, labs)
            gaps = gap_spans(trad_text)
            label_recs = [{"t": b, "p": p, "n": len(RE_HAN.findall(b))}
                          for b, p in split_sentences(trad_text)
                          if len(RE_HAN.findall(b))]
            write_book(out_dir, "native", bn, trad_text, label_recs)
            report["native"].append({
                "book": bn, "chars": len(strip_ws(trad_text)),
                "tokens": len(toks), "sents": len(label_recs), "cls": cls,
                "gap_spans": len(gaps),
                "max_gap": max((len(RE_HAN.findall(g)) for g in gaps), default=0),
                "note": "无简体对应，原生繁体",
            })
            st["native"] += 1
            st["native_chars"] += len(strip_ws(trad_text))
            continue

        sbn, sp = cands[0]
        simp_text = load_text(sp)
        al = align_pair(simp_text, trad_text)
        mech, mech_diff = mech_conv_check(simp_text, trad_text)

        if not al["ok"]:
            # --- 异版/异排：拒绝迁移，但仍作原生繁体收录 ---
            report["rejected"].append({
                "book": bn, "simp_book": sbn, "reason": al["reason"],
                "simp_len": al["simp_len"], "trad_len": al["trad_len"],
                "same_len": al["same_len"], "same_pos": al["same_pos"],
                "same_char": al["same_char"],
            })
            st["rejected"] += 1
            toks, labs = encode_stream(trad_text)
            if len(toks) >= 4000:
                cls = classify_genre(toks, labs)
                gaps = gap_spans(trad_text)
                label_recs = [{"t": b, "p": p, "n": len(RE_HAN.findall(b))}
                              for b, p in split_sentences(trad_text)
                              if len(RE_HAN.findall(b))]
                write_book(out_dir, "native", bn, trad_text, label_recs)
                report["native"].append({
                    "book": bn, "chars": len(strip_ws(trad_text)),
                    "tokens": len(toks), "sents": len(label_recs), "cls": cls,
                    "gap_spans": len(gaps),
                    "max_gap": max((len(RE_HAN.findall(g)) for g in gaps), default=0),
                    "note": "异版，无法迁移标点，按原生收录",
                })
                st["native"] += 1
            continue

        # --- 零误差：迁移标点 ---
        migrated = migrate_punct(simp_text, trad_text)
        toks, labs = encode_stream(migrated)
        if len(toks) < 4000:
            st["aligned_skipped_short"] += 1
            continue
        cls = classify_genre(toks, labs)
        gaps = gap_spans(migrated)
        label_recs = [{"t": b, "p": p, "n": len(RE_HAN.findall(b))}
                      for b, p in split_sentences(migrated)
                      if len(RE_HAN.findall(b))]
        write_book(out_dir, "aligned", bn, migrated, label_recs)

        report["pairs"].append({
            "book": bn, "simp_book": sbn,
            "chars": al["trad_len"], "pun_count": al["pun_count"],
            "mech_conv": bool(mech), "mech_diff": mech_diff,
            "cls": cls, "tokens": len(toks), "sents": len(label_recs),
            "gap_spans": len(gaps),
            "max_gap": max((len(RE_HAN.findall(g)) for g in gaps), default=0),
        })
        st["aligned"] += 1
        st["aligned_chars"] += al["trad_len"]
        st["aligned_puns"] += al["pun_count"]
        st["aligned_sents"] += len(label_recs)
        if mech:
            st["mech_conv"] += 1

    # ---- 3. 汇总句级样本 ----
    print("== 生成汇总句级样本 ==")
    n_sent = 0
    with open(os.path.join(out_dir, "sentences.jsonl"), "w", encoding="utf-8") as fh:
        for sub in ("aligned", "native"):
            d = os.path.join(out_dir, sub)
            for p in sorted(glob.glob(os.path.join(d, "*.trad.txt"))):
                bn = os.path.basename(p)[:-len(".trad.txt")]
                text = load_text(p)
                toks, labs = encode_stream(text)
                cls = classify_genre(toks, labs)
                cur = []
                for i, ch in enumerate(toks):
                    cur.append(ch)
                    if labs[i] > 0:
                        fh.write(json.dumps({
                            "source": bn, "cls": cls, "sub": sub,
                            "text": "".join(cur),
                            "punct": LABELS[labs[i]],
                            "nchar": sum(1 for c in cur if RE_HAN.match(c)),
                        }, ensure_ascii=False) + "\n")
                        n_sent += 1
                        cur = []
                if cur:
                    fh.write(json.dumps({
                        "source": bn, "cls": cls, "sub": sub,
                        "text": "".join(cur), "punct": "",
                        "nchar": sum(1 for c in cur if RE_HAN.match(c)),
                    }, ensure_ascii=False) + "\n")
                    n_sent += 1
    st["sentences"] = n_sent

    # ---- 4. 统计落盘 ----
    report["stats"] = dict(st)
    report["aligned_total_chars"] = st["aligned_chars"]
    report["native_total_chars"] = st["native_chars"]
    report["total_chars"] = st["aligned_chars"] + st["native_chars"]
    report["elapsed_sec"] = round(time.time() - t0, 1)
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)

    # ---- 5. 摘要 ----
    print("\n" + "=" * 66)
    print("繁简平行语料对齐器 —— 完成")
    print("=" * 66)
    print("  繁体 epub 总数        %d" % report["trad_total"])
    print("  零误差配对（已迁移）  %d   合计 %s 字 / %s 标点" % (
        st["aligned"], format(st["aligned_chars"], ","), format(st["aligned_puns"], ",")))
    print("  其中机械转换产物      %d   （标点迁移增量价值有限，下游降权）" % st["mech_conv"])
    print("  原生繁体              %d   合计 %s 字" % (
        st["native"], format(st["native_chars"], ",")))
    print("  异版拒绝配对          %d" % st["rejected"])
    print("  句级样本              %s" % format(st["sentences"], ","))
    print("  总字数                %s" % format(report["total_chars"], ","))
    print("  耗时                  %.1f 秒" % report["elapsed_sec"])
    print("\n  配对明细：")
    for r in report["pairs"]:
        print("    %-28s %9s 字  标点%7s  mech=%-5s  %-10s gap=%d" % (
            r["book"], format(r["chars"], ","), format(r["pun_count"], ","),
            r["mech_conv"], r["cls"], r["gap_spans"]))
    if report["rejected"]:
        print("\n  拒绝配对（异版/异排）：")
        for r in report["rejected"]:
            print("    %-28s %s" % (r["book"], r["reason"]))
    print("\n  输出目录：%s" % out_dir)


if __name__ == "__main__":
    main()
